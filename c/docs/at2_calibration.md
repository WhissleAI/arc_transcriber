# Arc Transcriber v2: calibration and steady live tags

Two things keep v2's tags trustworthy:

- **`calibration.json`**: post-hoc calibration of the tag heads (temperatures and thresholds), fitted on the dev split.
- **The live display policy**: steadies `transcript.partial_tags` while a person is still speaking.

The policy addresses three symptoms seen in the live demo:

- tags and chips changed while a person spoke: 0.32 tag changes per word and 2.4 chip changes per utterance;
- toxicity fired on benign words;
- low-confidence guesses showed as tags.

## calibration.json

The file sits in the model folder: the bundle root, or `tags/calibration.json`, or a blob named `calibration.json`.
`arc_at2_open` / `arc_at2_create` load it, and every result then uses it:

- **Frame heads** (`events`) can carry one cutoff per label: `"events": {"T": 1.0, "thresholds": [...]}`. An event is reported while its score is at
  or above its cutoff, one-shot and in live tags; a cutoff above 1 (1.01) switches that label off by default. The scores stay in
  `heads.events.p`, so an application can still apply its own cutoff.
- **Temperature.** Each head has its own temperature for each path. The audio path is used when encoder frames are given; the text path is used for words alone. Probabilities are `softmax(logit / T)` or `sigmoid(logit / T)`. This covers `arc_head.p`, span and name `p`, and `arc_utt_word_tag_p`.
- **Word tags.** A word gets class `c* = argmax_{c>=1} p_c` only if the calibrated `p_c* >= threshold` for that head.
- **Binary heads** (`wbin`, `bin`, `mbin`, `soft_mb`): a label fires when `p >= threshold[c]`. A threshold above 1 means the label never fires.
- **Heads switched off** never fire: `toxicity`, every `safety` label, `pii_ask`, `tt_sarcasm` and `ta_styles` (see below).
- **Abstain** applies to `cls` / `soft` heads: the label is shown only when `p_max >= threshold`. It is **opt-in** for results (`arc_at2_config.abstain = 1`). On the test set, abstaining cost act and intent2 macro-F1, so finals carry the best label by default. The live display policy always uses these thresholds for its chips.

Turning calibration off or requiring it:

- `arc_at2_config.calibration = -1` or `arc_at2_set_calibration(m, 0)` gives the raw model. Its output is exactly what you get without the file.
- `calibration = 1` makes the file required: opening fails with `ARC_E_MODEL` when it is absent.

API:

- `arc_utt_head_raw` gives the uncalibrated probabilities.
- `arc_utt_head_thresholds` gives the thresholds.
- `arc_utt_head_shown` tells you whether a head's label is shown (abstain or live display).
- `arc_utt_word_tag_p` gives the calibrated p of a word's tag.

arc-serve:

- `words[].tag_p`, `heads.<h>.shown` (cls / soft) and `heads.<h>.on` (thresholded binary heads) in results;
- per request, `calibrated=false` gives the raw model;
- for the whole server, `--uncalibrated` / `ARC_CALIBRATED=0`.

Format:

```json
{"format": "arc-at2-calibration", "version": 1,
 "paths": {"audio": {"heads": {"ent": {"T": 1.01, "threshold": 0.34, "dev": {...}},
                               "tox": {"T": 1.0, "threshold": 1.01, "off": true, "note": "..."},
                               "safety": {"T": 0.51, "thresholds": [1.01, ...], "notes": {...}},
                               "intent_lg": {"T": 1.0, "uncalibrated": true}, ...}},
           "text": {"heads": {...}}},
 "stream": {"margin": 0.15, "hold": 3, "commit_s": 2.5, "utt_min_words": 2, "utt_pause_s": 0.4, "first_show": 2}}
```

Regression and per-second heads are never calibrated. A head listed as `uncalibrated` keeps T = 1 and the raw rules.
This happens when the head has no dev labels on that path: `intent_lg`, `slurp`, and the audio-only heads on the text path.

## How it was fitted (dev only)

**Dump.** `tools/dump_at2_calib.py` dumps the leg-4 model's logits on the dev split:

- labels v4;
- at most 800 items per source, 14 sources, spoof excluded: 8,717 items on the audio path and 8,625 on the text path;
- same items, word alignment and masks as the recipe's evaluation.

**Fit.** `tools/at2_calibrate.py fit` fits each head on each path:

- **Temperature**: minimises NLL (golden-section search on log T).
- **Word heads**: the threshold that maximises token F1 (micro over non-none classes).
- **`wbin` / `bin` / `soft_mb`**: the threshold that maximises F1 of the positive class. A head stays off with fewer than 5 dev positives, or when its best F1 is below 0.05.
- **`cls` / `soft`**: the abstain threshold that maximises macro-F1, counting an abstained item as a miss. Heads with fewer than 200 labelled items get no threshold.
- **`safety`**: target precision 0.8. A label is on only if it has at least 20 dev positives and some threshold flags at least 10 items at precision 0.8 or better.
- **`tox`**: the same 0.8 target (see below).

**Tox and safety are off.**

- Dev has **no toxicity labels at all**. So `tox` was judged on an utterance proxy: an utterance is positive when the safety labels mark it TOXIC, PROFANITY or HARASSMENT, and it is flagged when any word gets a tox tag.
- Only 7 of 7,511 dev utterances are proxy-positive. No threshold reaches precision 0.8 (at 0.95 it is 0.018).
- Raw argmax tags **61% of all dev words** as toxic, which is the over-firing seen in the demo. Test agrees: 9 positive utterances, and 59% of words tagged.
- The 9 `safety` labels have 0 to 9 dev positives each, so 0.8 precision cannot be validated.
- Both stay off until there are labels to calibrate them on.

### Dev, audio path (raw -> calibrated)

| head | T | rule | raw | calibrated | ECE raw -> cal |
|---|---|---|---|---|---|
| ent | 1.01 | tag p >= 0.34 | F1 0.711 | 0.715 | 0.002 -> 0.002 |
| num | 0.96 | tag p >= 0.34 | F1 0.608 | 0.621 | 0.002 -> 0.001 |
| pii | 0.69 | tag p >= 0.48 | F1 0.981 | 0.983 | 0.000 -> 0.000 |
| claim_w | 0.83 | p >= 0.24 | F1 0.238 | 0.388 | 0.030 -> 0.018 |
| act | 1.01 | abstain < 0.46 | macro-F1 0.922 | 0.937 (cov 99.8%) | 0.009 -> 0.009 |
| intent2 | 0.98 | abstain < 0.22 | macro-F1 0.502 | 0.510 | 0.010 -> 0.010 |
| emo | 0.69 | abstain < 0.31 | macro-F1 0.324 | 0.325 | 0.209 -> 0.093 |
| role | 1.02 | abstain < 0.40 | macro-F1 0.615 | 0.619 (cov 95.6%) | 0.021 -> 0.019 |
| gender | 2.26 | abstain < 0.52 | macro-F1 0.917 | 0.918 | 0.056 -> 0.056 |
| overlap | 0.73 | p >= 0.93 | F1 0.450 | 0.563 | 0.138 -> 0.105 |
| ovl_speech | 0.81 | p >= 0.91 | F1 0.528 | 0.666 | 0.110 -> 0.091 |
| claim | 0.88 | p >= 0.75 | F1 0.360 | 0.417 | 0.205 -> 0.194 |
| tt_informal | 2.23 | p >= 0.68 | F1 0.353 | 0.411 | 0.297 -> 0.318 |

For `tt_informal`, temperature alone cannot fix ECE. The head was trained class-balanced, so its base rate is off, and a temperature does not move a base rate.
The text path and every head are in `calibration.json` (`dev` per head).

### `fit --strict` (1step Arc Full, 2.1+)

The dev labels for the newer heads are often few, or synthetic speech only, and a cutoff fitted on synthetic speech does not carry over to real speech. `--strict` therefore ships a cutoff only when it is supported, and otherwise keeps the raw rule (argmax / 0.5) instead of switching the head off:

- at least `--min_pos` (30) positives, and as many on real speech (items carry `real`);
- F1 up by `--min_gain` in two-fold cross-validation inside the fit data (items carry `fold`: whole recordings or sentences), no loss on real speech, precision 0.5 and recall 0.3 or better;
- labels named in `--keep` (default: every scam label) always stay at 0.5;
- word classes with fewer positives than `--min_pos` need p >= 0.5;
- a temperature is kept only if it lowers the cross-validated NLL; `cls` / `soft` heads get no abstain cutoff.

Fit on one half of dev and run `eval --no_abstain` on the other half.

## Test, evaluated once

The test set is `eval_test_v3`: the frozen test split, 13 sources, at most 600 items each, 6.9k items.
Temperatures and thresholds were frozen before this run. ECE uses 15 bins over top-1 confidence for softmax heads and over p for sigmoid heads.

**Default libarc config (abstain off):**

| head (audio) | raw | calibrated | ECE raw -> cal |
|---|---|---|---|
| ent F1 | 0.649 | **0.659** | 0.008 -> 0.007 |
| num F1 | 0.533 | **0.544** | 0.002 -> 0.003 |
| pii F1 | 0.956 | 0.956 | 0.000 -> 0.000 |
| syn F1 | 0.993 | **0.999** | 0.002 -> 0.002 |
| act macro-F1 | 0.888 | 0.888 | 0.009 -> 0.010 |
| intent2 macro-F1 | 0.559 | 0.559 | 0.105 -> 0.116 |
| emo macro-F1 | 0.447 | 0.447 | **0.279 -> 0.146** |
| gender macro-F1 | 0.891 | 0.891 | **0.072 -> 0.044** |
| role macro-F1 | 0.629 | 0.629 | 0.049 -> 0.047 |
| subject macro-F1 | 0.469 | 0.469 | 0.086 -> 0.081 |

| head (text) | raw | calibrated | ECE raw -> cal |
|---|---|---|---|
| ent F1 | 0.588 | 0.593 | 0.005 -> 0.011 |
| num F1 | 0.464 | 0.464 | 0.002 -> 0.004 |
| pii F1 | 0.935 | 0.940 | 0.000 -> 0.000 |
| emo macro-F1 | 0.308 | 0.308 | 0.177 -> 0.110 |
| role macro-F1 | 0.438 | 0.438 | 0.052 -> 0.029 |
| act macro-F1 | 0.899 | 0.899 | 0.010 -> 0.016 |

With `abstain = 1`, for reference, abstaining cost macro-F1:

- act: 0.888 -> 0.870 (99.4% coverage)
- intent2: 0.559 -> 0.546 (93% coverage)
- role: 0.629 -> 0.608
- text act: 0.899 -> 0.854

That is why abstain is off by default.

Emotion reliability on audio, test. Each cell is mean confidence -> accuracy, with the item count in brackets:

| bin | raw | calibrated |
|---|---|---|
| 0.47-0.53 | 0.51 -> 0.82 (235) | 0.50 -> 0.61 (112) |
| 0.60-0.67 | 0.63 -> 0.95 (403) | 0.64 -> 0.82 (163) |
| 0.73-0.80 | 0.76 -> 0.97 (173) | 0.77 -> 0.94 (332) |
| 0.87-0.93 | 0.88 -> 1.00 (15) | 0.89 -> 0.97 (269) |

The raw emotion head is under-confident (T 0.69 sharpens it).
`intent2` and `act` ECE get slightly worse on test, though intent2 has only 422 test items. Dev and test intent2 also differ in mix.

## The live display policy

The stream path is `arc_at2_stream_*` (TAGS and LIVE records) and arc-serve's `transcript.partial_tags`.
The tag layer re-reads the whole open utterance at every update, and it was trained on full utterances only. So earlier words re-tag as context arrives, and a near-tie between labels can flip back and forth. The policy (`src/arc_at2_live.c`) sits between the read-out and the record:

- **Threshold.** A word's tag shows only when its calibrated p is at least the head's threshold.
- **First tag.** A new word's first tag shows at once if it clears the threshold by `margin` (`first_show = 2`). Otherwise it waits for the hold.
- **Hysteresis.** A shown label changes only when another label beats its current p by `margin` for `hold` consecutive updates. A shown tag goes back to none only once its p falls below `threshold - margin`, again for `hold` updates. Updates where the challenger does not clear the bar reset the count.
- **Commit.** A word ending `commit_s` or more behind the live edge locks, and never changes before the final.
- **Utterance labels** (intent2, act, emo, subject) stay hidden until the utterance has `utt_min_words` words or a `utt_pause_s` pause. The first label shown must clear the head's threshold. After that, the same margin and hold apply.
- **The final is never held back.** It is the utterance's own read-out, so act and question labels may change at the final.
- `stable` per word means the word is locked, or its label has settled (shown for 2 or more updates with no challenger).

| parameter | default | stream config | arc-serve query |
|---|---|---|---|
| margin m | 0.15 | `hold_margin` | `hold_margin` |
| hold k | 3 updates | `hold_updates` | `hold_updates` |
| commit L | 2.5 s | `commit_s` (< 0: never) | `commit_s` |
| utterance gate N | 2 words | `utt_min_words` | `utt_min_words` |
| pause | 0.4 s | `utt_pause_s` | `utt_pause_s` |
| first tag | 2 (when clear by m) | `first_show` (1 at once, -1 never) | `first_show` |
| off | | `raw_partial_tags = 1` | `partial_tags_raw=1` |

The defaults come from calibration.json's `stream` section, else from the built-in values, which are the same. A stream config value overrides them.

### Tuning (dev audio only)

`tools/arc_at2_live_eval.c` measures live stability headlessly (nothing is played). It streams each clip once at 70,6 with 100 ms chunks plus 1 s of trailing silence, records every TAGS read-out, then replays the policy over the recording for each parameter set. The replay calls the same `arc_at2_live_*` code the library runs; `--library` checks it gives identical numbers.

The metrics follow `deploy/demo/stream_wav.mjs`, with toxicity labels left out as on the page:

- **flicker**: displayed word-tag changes per final word, including a word gaining its first tag, and changes at the final;
- **relabels**: shown tags switched to another tag or removed, before the final;
- **chip changes per utterance**;
- **word-to-tag latency**: audio seconds from a word appearing to its first tag;
- **agreement**: the live display against the final.

The grid covered m {0.05..0.4}, k {1,2,3}, L {0.8, 1.5, 2.5, never}, N {2,4,6} and first_show {0,1,2}, on 65 dev clips from 13 sources.

The trade-off is real:

- Holding labels back stops relabels. But a held label that turns out wrong is fixed at the final, and every delayed tag appearance counts as flicker.
- `first_show = 2` with k = 3 sits at the knee.
- N above 2 adds a hidden-to-shown change to every utterance and raises chip changes.

### Before / after

These numbers are measured through libarc's own stream path with `--library`, on one thread for repeatability. "Raw" is the model as it was, uncalibrated with no policy; "policy" is calibrated with the defaults above.

Results vary slightly with the thread count, because of float reduction order. The demo's 0.32 flicker and 2.4 chips came from a 4-thread server; on one thread example_synth gives 0.36 and 2.1.

| | example_synth raw | policy | 52 held-out dev clips (117 utts) raw | policy |
|---|---|---|---|---|
| flicker per word | 0.362 | **0.217** | 0.155 | **0.087** |
| relabels per word | 0.232 | **0.029** | 0.067 | **0.001** |
| chip changes per utterance | 2.13 | **1.13** | 1.10 | **0.73** |
| word-to-tag latency, mean | 0.07 s | 0.35 s | 0.48 s | **0.29 s** |
| agreement live vs final | 0.876 | 0.782 | 0.940 | 0.929 |
| shown tags equal to the final's | 0.761 | 0.700 | 0.790 | **0.861** |
| changes at the final | 3 | 9 | 28 | 78 |
| intent chip shown / agrees | 100% / 0.85 | 92% / 0.81 | 100% / 0.97 | 96% / 0.94 |

Through arc-serve, as the demo runs it (4 threads, `node deploy/demo/stream_wav.mjs example_synth.wav --fast`, with `--raw-tags --calibrated 0` for the raw run), example_synth's flicker goes from 0.319 to 0.203 and its chip changes per utterance from 2.38 to 1.13.

The tuning set (65 other dev clips) gave flicker 0.166 -> 0.100, relabels 0.087 -> 0.001, chips 0.96 -> 0.69 and agreement 0.950 -> 0.927.

What the policy costs:

- More changes land at the final: a held or hidden label is corrected there.
- Fewer tags are shown live: 105 of 180 final-tagged dev words were shown live, against 168 of 181 raw. When a tag is shown, it agrees with the final more often.
- On example_synth's 69 words, agreement with the final drops.

A screen that wants every tag as early as possible can use `first_show=1` or `hold_updates=1`.

## Reproduce

```sh
# dev and test logit dumps (the training recipe's code; GPU), then fit on dev and evaluate test once
python tools/dump_at2_calib.py --code MODEL_CODE --asr final_asr.nemo --tag final_tag.pt --labels DEV_LABELS \
    --sets dev/gen_vox=DEV_SHARDS/gen_vox ... --out dump_dev
python tools/at2_calibrate.py fit --dump dump_dev --out calibration.json --report dev_report.json
python tools/at2_calibrate.py eval --dump dump_test --calib calibration.json --out test_report.json --no_abstain
# live stability (headless): a grid over the policy, or the library's own path
make ARC_ORT=/path/to/onnxruntime
build/nft2/arc-at2-live-eval MODEL_DIR --list dev_wavs.txt --threads 1 --grid "0.05,0.15,0.25;1,2,3;1.5,2.5,1000;2,4;1,2"
build/nft2/arc-at2-live-eval MODEL_DIR ../examples/example_synth.wav --threads 1 --library
build/nft2/arc-at2-live-eval MODEL_DIR ../examples/example_synth.wav --threads 1 --raw --uncalibrated
```
