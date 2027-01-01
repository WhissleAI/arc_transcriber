# Changelog: libarc

Library versions of the C runtime in `c/` (`ARC_VERSION`). The ABI has been 2 throughout. Model versions are listed on the
[model page](https://huggingface.co/WhissleAI/arc-transcriber).

## Unreleased

- New: add-on heads of the 1step Mini library (`arc_heads_open` / `arc_heads_listen`; Python `arc_at2.Heads`; tool
  `arc-heads`). **Voice style** (whisper, singing, laughing) and **Everyday sounds** (cough, sneeze, siren, typing and others)
  and **Stuttering** (not a diagnosis); test versions (Voice style and Everyday sounds 0.2, Stuttering 0.1): they miss many sounds, so use them as hints. Files: `scripts/fetch_model.sh at2-heads-voice`.
  Needs the ONNX Runtime build. See [docs/HEADS.md](docs/HEADS.md).

## 1.8.5 (2026-12-26)

- **Fixed: 1step Arc Full and Large crashed when they were opened, if the library had been built on Debian** (also in Debian-based Docker
  images such as `python:3.11-slim`), in 1.8.3 and 1.8.4. A system function was used without its declaration, so an address was cut in
  half. The macOS download and 1step Arc Mini were not affected, and results are the same. If you built 1.8.3 or 1.8.4 on Linux, build
  again.
- **Fixed: the tags of 1step Arc Full and Large were read with half a second of silence behind the clip.** Versions 1.6.0 to 1.8.4 do this
  with Large, 1.7.0 to 1.8.4 with Full. The library adds the silence so that the last words are not lost, but the tags were trained
  without it, and the end of the clip sounded different to them.
  - **The words do not change, and neither do their times.** In our checks they were the same on every clip.
  - **The tags change.** The voice reading (male or female) of Full suffered most: on 518 far-microphone clips, 417 are now right
    instead of 319. Other tags change on some clips, mostly between answers that were close, such as intent, subject and role. How much
    of the private details is found stays the same.
  - Large changes only a little: on 60 clips, its voice reading stayed the same.
  - 1step Arc Mini never had the silence. Its results do not change.
- **Measure your own cut-offs and calibrations again** if you set them on scores of Full or Large from an older version. One cut-off inside
  1step Arc Full 2.1.0 is affected as well: swearing is now marked wrongly a little more often (in 49 of 925 test clips without it, before 33).
- New: `arc_at2_clip_end` (Python: `Model.clip_end`) says what the tags hear at the end of a clip: `none` from this version on.
- One transcription with Full takes a little longer, up to about 0.1 s on an Apple laptop; memory use stays the same.
- Every build now stops at a call of an undeclared function instead of only warning. A new test opens a model from a plain folder and
  from a folder of links, and the checks also run on Debian.

## 1.8.4 (2026-12-26)

- New: `arc_at2_set_names_search` (Python: `Model.set_names_search`). The names list is looked for in all words, not only in words
  tagged as names, so that lists of medicines, products or part names work. A run of up to five words that sounds like an entry is
  checked by the names linker and comes back `linked`, `abstain` (unsure) or not at all; the words stay as heard. **Off for every
  package published so far**, with the same results as 1.8.3; a package's linker file can switch it on (`names_search` in its
  metadata) and carry its own cut-offs (`names_rule`). While it is on, the older check of tagged names does not run.
- The rule depends on the length of the list. **Up to 20 entries, a link needs a clearer lead over the second candidate (.9 instead of
  .6)**, because a short list makes any entry look like the best one. From 501 to 3,000 entries, only whole entries or aliases are
  linked. Above 3,000 nothing is linked; close entries come back as unsure.
- New: `tags/linker_q4.safetensors`, a names linker with a 4-bit name table (28 MB), as an optional file. Older libraries ignore it.
- Changed: with the default components, a names linker that cannot be read no longer stops the model from opening. The model works as
  if the file were absent, and `arc_at2_set_names` fails with the reason. Asked for by name (`ARC_AT2_LINKER`), it is still an error.
- **Fixed: wrong numbers in the Hindi line.** Phone numbers, card numbers, ticket numbers, amounts and years could come out with
  digits changed, dropped or added. Every number of the English is now put into the Hindi digit for digit, whether it was written
  ("555-015-2601") or said ("double five five", "oh", "eighty eight oh three"), and a last check compares the numbers of both lines, both ways. **If they do
  not agree, that sentence has no Hindi**, and `arc_utt_hindi_why` (Python: `utterance.hindi_why`) says why. So an app must be ready for a
  sentence without Hindi. Live Hindi follows the same rule and never marks part of a number as stable. Sentences without a number
  come out exactly as in 1.8.3. The order of separate numbers is not checked, because Hindi often turns it round. A number said in
  groups keeps them ("forty two seventeen" is "42 17"); a year stays one number (1995). Measured with 1step Arc Mini 2.1.0: in 1,050
  made-up numbers of 2 to 8 groups (tens, teens, single digits, "oh", "zero", hundreds, "double" / "triple", with and without pauses)
  all digits were right in 1,037 and 13 sentences had no Hindi (on a first set of 1,050, 1.8.3 had 212 right). On 150 ordinary test sentences the score fell from
  65.05 to 63.72 chrF, mostly because 3 of them have no Hindi now; these sentences were run three times while the rules were made.
- Fixed: several tables of the names linker were built at first use without a lock. Two engines on two threads could both build them, and
  a first search or link could read a half-made table. `make tsan` runs the test for it under the thread sanitizer.
- Changed: a names linker file with a scale of 0 or less is refused. An unreadable link in a model folder is reported as "is there
  but cannot be opened" instead of as missing.
- Experimental, off by default: `arc_at2_set_listen` (Python: `Model.set_listen`), 1step Arc Mini only, for medicine lists. Finished
  utterances are read a second time with the list in mind; finds are links beside the unchanged transcript.

## 1.8.3 (2026-12-26)

- New: `arc_at2_set_sound_only` (Python: `Model.set_sound_only`). The named heads are read from the sound alone, by a second pass of
  the tag layer without the words. Off by default; when off, results are identical to 1.8.2.
- New: `arc_voiced_seconds` (Python: `arc_at2.voiced_seconds`), seconds of voiced sound in a clip, without a model. On silence and
  noise the voice heads give confident answers; use this to wait for enough speech before showing them.

- New: live Hindi for 1step Arc Mini. `hindi = ARC_AT2_HINDI_LIVE` (Python: `stream(hindi="live")`) now sends `LIVE` records with
  `hindi` and `hindi_stable` while someone is speaking. Before, Mini gave Hindi only on finals. With Hindi off or on finals only,
  results are identical to 1.8.2.

- **Changed, for packages that ask for it:** word times of 1step Arc Full and Large. Their recogniser writes a word about 0.4 to 0.5 s after
  it is said, and word times carried that delay. A package can now state the delay, per lookahead (`word_times` in `calibration.json`); libarc then
  moves starts back and gives each word a length that fits it, in results, streams, tags and linked names. **If your app already
  subtracts a delay, stop doing so when `arc_at2_word_times(m)` returns 1** (Python: `Model.word_times_corrected`). Packages
  without the section, which is all published ones so far, keep their times. Words, tags and scores do not change.
- New: `arc_at2_word_cover` (Python: `Model.word_cover`), the stretch of sound to mute so that a word is very likely hidden whole. It needs
  margins measured for the package and fails without them. How exact word times are: `docs/v2/README.md`.

- Fixed: a damaged names linker file could make the library read outside its memory (1.8.0 to 1.8.2). It took a
  `tags/linker.safetensors` with values that are not numbers, and a names list. Such a file is now refused: at opening, or by
  `arc_at2_set_names` if the damage is in the large name table. Intact files are not affected; their results are the same.
- Fixed: 1step Arc Full and Large did not open from a folder of symbolic links, such as the Hugging Face cache, with ONNX Runtime
  1.24 or later ("External data path ... escapes model directory"). The prebuilt release has 1.23.2 and was not affected, nor was 1step
  Arc Mini.

## 1.8.2 (2026-12-24)

- Text handling no longer depends on the system locale: under a UTF-8 locale, words with accented or other non-ASCII letters could
  be split (#38).
- Fixed: `raspberry-pi/install.sh`, `deploy/fetch_weights.sh` and the Hugging Face endpoint file asked for Arc v1 Mini without a
  revision. Since the model repository moved to the 1step Arc models, they fetched weights that Arc v1 code cannot open. They now
  pin revision `v1.2.0`.
- New example: `c/examples/at2_live.c`, live audio from stdin to transcript, tags and linked names.
- Documentation reorganised around 1step Arc Mini, Full and Large; the previous generation moved to `docs/V1.md`.

## 1.8.1 (2026-12-23)

- Python binding: live tags in a stream no longer vary between identical runs. The binding's copy of `arc_at2_stream_config` lacked
  the header's last seven fields (the live display settings), so libarc took them from unrelated memory. Affected: `Model.stream()`
  `tags` and `live` records in the Python binding of 1.6.0 to 1.8.0 (tags shown, `stable`, and the intent, act, emotion and
  subject labels). Not affected: words, times, `final` records, the per-head probabilities, one-shot calls, `arc-serve`, C callers.
- Python binding: `arc_at2_config` also lacked its last two fields (`calibration`, `abstain`).
- Tests: `make -C c test` compares every struct of the Python binding with `c/include/arc.h`.

## 1.8.0 (2026-12-23)

- **1step Arc Full 2.1.0 needs this version.** Its sound, emotion, speaking-style and speaker-change heads also read two early
  encoder layers. libarc carries those layers next to the encoder output, one-shot and in streams, and adds the heads' extra scores.
- Older bundles (1step Arc Full 2.0.0, Mini, Large) give the same output as with 1.7.0. libarc 1.7.0 refuses a bundle that needs
  1.8.0, with a message that says so (`ARC_E_VERSION`, `arc_at2.VersionError`).
- `asr/` and `tags/` folders from different bundles now fail at load with a clear message when their early layers do not match.
- Calibration: `c/tools/at2_calibrate.py fit --strict` ships a cutoff only where the development data supports it; `calibration.json`
  can set a threshold per sound event.
- Tests: clips with no recognised words (empty, silence, noise) give finite scores, one-shot, streamed and next to speech.
- `release/small/at2-full-2.1.0.json.in` is the registry entry for 1step Arc Full 2.1.0. `models/at2-full.json` has pointed at 2.1.0 since 2026-12-23.
- Export and packaging: `export_at2_asr.py --early`, `export_at2_tags.py`, `release/small/build_small_release.py --snap`,
  `release/small/parity_early.py`.

## 1.7.0 (2026-12-20)

- 1step Arc Full and 1step Arc Mini in the `arc_at2` layout (`asr/`, `tags/`, `hindi/`); Mini's speech model runs in libarc's own C,
  without ONNX Runtime.
- `arc_create_ex` with `ARC_TRANSCRIPT_ONLY`, `arc_encode_states`, `arc_encode_frames80`, `arc_at2_word_pieces`.
- `scripts/fetch_model.sh` reads gated Hugging Face links with `HF_TOKEN` or the `hf auth login` token.

## 1.6.0 (2026-12-12)

- `arc_at2_open` with a load config (components, heads, precision, threads, lookahead), error codes (`arc_last_error_code`), and the
  `MANIFEST.json` `min_libarc` check.
- `calibration.json`: per-head temperatures and thresholds; steady live tags.
