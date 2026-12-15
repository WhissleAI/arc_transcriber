# Speaker focus (`arc_focus_*`, arc-serve `speaker_focus`)

Our counterpart to Speechmatics' Speaker Lock: keep the main caller's words, drop or mark a quieter talker in the
background (a TV, a second person in the room). Opt-in; `speaker_focus=off` (the default) leaves every response
byte-for-byte unchanged.

## What it is (and is not)

The v2 model has **no speaker signal**: no diarization head, no speaker embedding. Its only speaker-related outputs
are utterance heads (`n_spk`, `overlap`, `ovl_speech`, `role`, `gender`), the frame events `scene.background_speech`
and `meta.overlap` (coarse: one span per utterance), and a frame `chg` head. libarc's diarization (`arc_speaker.c`)
belongs to Arc Mini (v1): it reads that model's diarization slot head and embedding, which the v2 bundle does not
have, so it cannot be reused without a model change.

So speaker focus is a **level gate on the dominant talker**:

- the audio is cut into 10 ms frames; a frame is the main talker's when its level is within `margin_db` (12) of the
  reference, the 98th percentile of the frame levels within 5 s of it;
- the gate stays open 150 ms after such a frame (offline it also opens 50 ms before one); closed frames are
  attenuated by 30 dB, with a 50 ms release;
- `speaker_focus_action=ignore` (default) feeds the gated audio to the ASR; `retain` leaves the audio alone and marks
  each word `focus: "background"` when none of its audio (from 0.4 s before its RNNT start to 0.1 s after its end:
  the RNNT emits a word up to ~0.3 s after its audio) was kept by the gate, else `"main"`.

It removes the other talker **where the main talker is silent** (before, between and after the caller's words). It
cannot split overlapped speech: the background talker's words said over the caller stay, and so does the damage
overlap does to the caller's own words. Batch requests use the whole clip (non-causal reference, look-ahead); live
sessions are causal (until the main talker has been heard, an earlier talker is not gated).

## Evaluation

Sets (`~/arc_models/sm_linden_cmp`): `an4_bg` = AN4 test clips with a second AN4 speaker mixed 8 dB under the caller
(RMS) over the whole clip; `an4_clean` = the same clips without it; `pub3` = 450 public clips (earnings calls, court
audio), single main talker. Scoring: `score.py` (alphanumeric exact match) and `score_pub.py` (WER). Model: the
released 2.0.0 int8 bundle, batch route, 560 ms chunks.

**Threshold.** The retain marks' word window (~0.3 s RNNT lag) came from a probe on the clean versions of clips
400-599; `margin_db` was the only value picked, on the held-out slice **clips 400-599** of `an4_bg` / `an4_clean` (the rule, fixed
before looking: the best `an4_bg` exact with at most 1 point lost on `an4_clean`):

| margin_db | an4_bg exact | an4_clean exact |
|---|---|---|
| off | 26.5% | 82.5% |
| **12** | **33.5%** | **82.0%** |
| 15 | 30.0% | 83.5% |
| 18 | 29.5% | 83.0% |
| 24 | 29.0% | 82.0% |

**Test** (first 400 clips, never used for picking; `speaker_focus=main`, `ignore`, margin 12):

| | an4_bg exact (CER) | an4_clean exact (CER) | pub3 WER |
|---|---|---|---|
| off (released 2.0.0) | 24.8% (46.0%) | 80.0% (3.8%) | 6.2% |
| off, rerun on this branch (same server, 2 threads) | | 79.2% (3.9%) | 6.2% |
| **speaker_focus=main** | **28.2% (43.6%)** | **78.8% (4.5%)** | **6.6%** |
| Speechmatics Linden 1 (12-14 head-to-head, for scale) | ~80% | | |

On the test clips the gain is smaller than on the held-out slice (+3.4 points against +7: the held-out pick is
optimistic). The clean set loses 1.2 points against the released run, 0.4 against a rerun of the same server with
focus off (two runs of the same model differ by 0.8 points here: thread count changes the numerics). pub3's WER gets
worse in both comparisons (6.2% -> 6.6%; 155 of 450 transcripts change, mostly small re-decodes of words next to the
gated pauses, sometimes a soft final word). **It does not meet the bar
(a clear gain with no loss on clean speech), so it stays off by default** and is documented as an experimental
option.

Why the ceiling is low: with the caller's own clean audio as a perfect oracle of when the caller speaks, dropping
every word outside the caller's speech reaches only ~37% exact on the held-out `an4_bg` slice. Most of the 2.0.0
model's errors on `an4_bg` are words of the two voices interleaved inside the caller's speech and caller words
damaged by the overlap (and 25 of the first 400 clips come back empty), not separable extra words before or after
the caller. A word-level filter (drop words whose level is far under the loudest word) did worse than the audio gate
(it also drops the caller's quiet letters such as F and S).

Also measured (simulation, no new parameters): gating only the clips where the baseline pass fired
`scene.background_speech` (158 of 400 `an4_bg`, 0 of 400 `an4_clean`, 62 of 450 `pub3`) gives 26.2% / 80.0% / 6.3%:
no clean loss, but most of the gain goes too.

Eval scripts and results: `~/arc_models/sm_linden_cmp/focus_eval/` (`run_arc_focus.py`, `offline*.py`, `gate_probe.py`,
`oracle_*.py`; results under `focus_eval/<set>/results/`).

## Next steps

1. **A real speaker signal**: an enrolled caller voiceprint (`speaker_focus=enrolled`, refused with 400 today) needs
   a speaker embedding; v2 has none. Options: a small speaker-embedding head on the v2 encoder frames (trained with
   the background-talker augmentation already running), or porting Arc Mini's diarization slot head to v2.
2. Training-side: the background-talker augmentation run attacks the root cause (the model transcribing both voices
   and damaging the caller's words), which no post-hoc gate can fix.
3. The gate's perturbation of clean audio (pub3) may shrink with a gentler floor or by gating only when
   `scene.background_speech` fires (live: from the next utterance on); not tuned here to keep the test sets clean.
