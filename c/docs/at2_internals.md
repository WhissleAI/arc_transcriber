# How libarc runs 1step Arc models

For people working on libarc. Commands run from the `c/` folder unless they start with `c/`.
To use it in an app, read the [developer guide](../../docs/v2/README.md) and the
[C API](../../docs/v2/api-c.md).

Unless a section says otherwise, the numbers here were measured on the first v2 checkpoint (`at2-v2-int8`, now followed by
1step Arc Large). 1step Arc Mini has its own recogniser (Moonshine, in libarc's C). Current results for each model are on the
[model page](https://huggingface.co/WhissleAI/arc-transcriber).

## Speech recogniser (`asr/`)

The recogniser of 1step Arc Large and Full (a cache-aware streaming FastConformer RNNT; Large: 24 layers, d 1024, 128 mels;
Full: 17 layers, d 512, 80 mels; chunks of 160 ms at `[70,1]`, 560 ms at `[70,6]` and, in Full, 1.12 s at `[70,13]`) runs on the same ONNX Runtime backend as nft2, with libarc's own log-mel, chunk loop and greedy
RNNT (`src/arc_at2_asr.*`). What it hands the tag and Hindi parts: [docs/at2_contract.md](at2_contract.md).

```bash
python tools/export_at2_asr.py --nemo final_asr.nemo --out models/at2/asr          # 4 graphs, one encoder.weights
python tools/quantize_at2_asr.py --src models/at2/asr --dst models/at2/asr_int8    # optional int8 encoder
python tools/dump_at2_asr.py --nemo final_asr.nemo --manifest set.jsonl --att 70,1 --out ref_70_1   # PyTorch reference
python tools/compare_at2_asr.py models/at2/asr ref_70_1 --att 70,1                 # onnxruntime vs PyTorch
make ARC_ORT=/path/to/onnxruntime && build/nft2/test_at2_asr models/at2/asr 70,1 set.jsonl ref_70_1   # libarc vs PyTorch
```

## Models, tags and names

A v2 model folder holds `asr/` (the streaming FastConformer RNNT on ONNX Runtime, see
[docs/at2_contract.md](at2_contract.md)) and `tags/` (the tag layer and names linker, libarc's own C, no ONNX
Runtime). `arc_model_kind(dir)` tells a v1, NFT2 or v2 folder apart; the v1 and NFT2 calls are unchanged.

```c
arc_at2* m = arc_at2_create("arc-transcriber-v2", 4, err, sizeof err);
arc_name_entry kb[] = {{.name = "Jabari Smith Jr.", .kind = "person"}};
arc_at2_set_names(m, kb, 1);                          /* encoded once */
arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);  /* asr/ + tags/; one utterance */
arc_result* t = arc_at2_tag_text(m, "call Jabari Smith", NULL);   /* typed text: tags/ only */
const arc_head* h;
int nh = arc_utt_heads(r, 0, &h);                     /* every head's read-out */
```

`arc_at2_open(dir, &config, ...)` picks what loads: components (ASR, tags, linker, Hindi), the tag heads to compute,
precision, threads, lookahead, mmap or in-memory load, or the C parts from memory buffers. It also checks the bundle's
`MANIFEST.json` `min_libarc`. Errors carry `arc_last_error_code()` categories. See the developer docs in
[docs/v2](../../docs/v2/README.md): recipes per use case, the tag catalogue, the C and Python API, and prebuilt binaries.

`arc_at2_tag_words(m, H, T, words, n, opt)` tags another recogniser's words, with or without the v2 encoder frames.
Results are ordinary `arc_result`s: `arc_utt.tags` are the word heads' spans (`ent`, `num`, `pii`, `tox`, then
`claim_w` as `"claim"`) with their v2 labels (`entity.mention.person`, `entity.number.percent`, ...), `arc_word.tag` the
first of them over the word, `arc_utt.intent` the `intent2` head, `arc_utt.act` the `act` head (none: no label),
`arc_result.events` the `events` head's runs, and `arc_result.names` one record per entity span whose type is a
name (person, team, organization, place, product, event, law, work, space kinds; at most 8 words).

`tags/` is written by `tools/export_at2_tags.py` from the checkpoint (weights are not in git):

| file | |
|---|---|
| `tags.json` | dims, the heads in output order (name, kind, size, labels, regression z-stats), linker dims and thresholds |
| `tags.safetensors` | tag layer, float32 (85 MB); `--int8`: int8 linear weights + float16 row scales (25 MB) |
| `linker_q4.safetensors` or `linker.safetensors` | names linker, optional. The 262,144 x 192 n-gram table is nearly all of it: float32 203 MB, float16 103 MB, 8-bit 54 MB, 4-bit 28 MB. The first file that is there is used; a damaged one is not replaced by the other. Libraries before 1.8.4 do not open a model whose `linker.safetensors` has an 8-bit or 4-bit table, so ship that one as `linker_q4.safetensors`, which they ignore |
| `tokenizer.model` | the ASR SentencePiece model (BPE, 1,024 pieces): words are re-tokenised one by one |

### Tag layer

`src/arc_at2_tags.c`. Word channel: each word tokenised alone (`src/arc_at2_spm.c`, SentencePiece BPE, at most 512
pieces), piece embeddings + positions, 2 pre-norm transformer layers (d 512, 8 heads, GELU FF 2,048), LayerNorm, mean
over each word's pieces. Trunk: `[CLS] + encoder frames (LayerNorm 1,024 -> 512, + sinusoid) + words (+ position)`,
each with a type embedding, 4 pre-norm layers with full attention, LayerNorm. Heads are linear layers on CLS, on the
word rows or on the frame rows (80 ms). A 1step Arc Full trained with early-layer branches (`tags.json` `early`, libarc >= 1.8.0)
also adds small residuals computed from encoder layers 2 and 5 to its sound-event, emotion, style and speaker-change logits
([at2_contract.md](at2_contract.md#early-encoder-layers-optional-1step-arc-full-with-early-layer-branches-libarc--180)). Decoding (`arc_at2_tags_decode`):

| kind | read-out |
|---|---|
| `word` | per-word softmax; spans = maximal runs of one non-zero argmax class (p: its mean probability) |
| `wbin` | per-word sigmoid; spans = runs >= 0.5 |
| `cls` / `soft` | softmax; `cls` also the argmax label |
| `bin` / `mbin` / `soft_mb` | sigmoid per label |
| `reg` | the output de-normalised with the training mean / sd (values in the label's units) |
| `frame` | per-frame sigmoid; events = per class, runs of frames >= 0.5 |
| `sec` | sigmoid of the per-second mean logit (second s = frames with floor(0.08 t) = s) |
| `fbin` | per-frame sigmoid |

The heads of the release checkpoint (labels in `tags.json`):

| head | kind | n | |
|---|---|---|---|
| `ent` | word | 408 | entity mentions and terms (`entity.mention.person`, ...) |
| `num` | word | 28 | numbers (`entity.number.percent`, ordinal, duration, ...) |
| `pii` | word | 14 | contacts / personal data (`entity.contact.phone`, ...) |
| `tox` | word | 9 | toxicity spans |
| `claim_w` | wbin | 1 | words of a factual claim |
| `pii_ask` | bin | 1 | asks for personal data |
| `safety` | mbin | 9 | safety categories |
| `intent_lg` / `intent_j2` / `intent2` / `slurp` | cls | 36 / 24 / 92 / 92 | intent taxonomies (`intent2` is `arc_utt.intent`) |
| `act` | cls | 8 | dialogue act |
| `subject` / `subject_llm` | cls | 12 / 17 | topic |
| `tt_informal` / `tt_confhes` / `tt_sarcasm` | bin | 1 | tone of the text |
| `claim` / `claim_cw` | bin | 1 | has a claim / a check-worthy claim |
| `emo` | soft | 5 | emotion (neutral, happy, angry, sad, surprised) |
| `dim` | reg | 3 | arousal, dominance, valence |
| `tone` | reg | 3 | speed, pitch, volume |
| `ta_rate` / `ta_pitch` | cls | 3 | speaking rate / pitch range band |
| `ta_styles` | soft_mb | 5 | whisper, shout, laughing / crying / singing speech |
| `role` / `gender` | cls | 17 / 5 | speaker role, gender |
| `syn` | bin | 1 | synthetic speech |
| `n_spk` | cls | 3 | speakers (1, 2, 3+) |
| `overlap` / `ovl_speech` | bin | 1 | overlapping speech |
| `pausing` | cls | 2 | normal / frequent pauses |
| `vm` | reg | 18 | voice measures (words/s, pauses, F0, loudness, jitter, shimmer, HNR) |
| `events` | frame | 47 | sound and channel events |
| `ast` | sec | 31 | per-second sound tags |
| `splice` / `chg` | fbin | 1 | splice point / speaker change |

On the text path (no frames) the frame heads are absent and the audio-judged utterance heads (`dim`, `tone`, `ta_*`,
`gender`, `syn`, `n_spk`, `overlap`, `ovl_speech`, `pausing`, `vm`) carry no information.

### Names linker

`src/arc_at2_link.c`. Each list entry's spoken form (lower case, digits spoken, `-` as a space, a final `'s`
dropped) and aliases are encoded once (`arc_at2_set_names`): hashed character 3/4-grams, phonetic 2/3-grams, words and
the whole key, mean-pooled from a 262,144-row table, MLP, plus a kind embedding, normalised. A mention (trunk word
states over the span, mean and max, + the same encoder over the heard words + the expected kind) scores the whole list
in one matrix product; the top 32 are reranked with 15 string / sound-alike features and a not-in-list logit. Then
the list check (an exact name / alias, or a partial name held by one entry) and the string snap (difflib ratio,
phonetic key) turn `not_in_list` / `abstain` into `linked` (`arc_name.via` "alias", "partial", "snap"). Thresholds
`t_link` / `t_nil` (0.5) are in `tags.json`.

### Looking for the list in all words (1.8.4)

`arc_at2_set_names_search(m, 1)`: every run of 1 to 5 words that sounds like a list entry is offered to the linker, tagged as a
name or not, and one rule decides. The older check of tagged names does not run then. The transcript never changes; each record
has the words as heard beside the entry. A package can switch it on itself: metadata `names_search` = `1` in the linker file, which
may also carry its own cut-offs (`names_rule`). Without that mark it is off.

- sound score needed: .82 + .1 log10(entries / 50), never below .82 or above .90
- linker: confidence at least .3, "not in the list" below .5, lead over the second entry at least .6 (.9 for lists up to 20)
- 501 to 3,000 entries: only a whole entry or alias links; a part of one ("sugar" for "invert sugar") comes back as `abstain`
- above 3,000: nothing links, everything comes back as `abstain` with its candidate

A missing linker file, or one that cannot be read, does not stop the model: `arc_at2_set_names` then fails and says which.

Measured with 1step Arc Mini's 60,000 save, on what it heard. Right: listed terms said that were linked. False: links per 1,000
words to entries not said, away from any known term. 95% ranges by recording.

| held-out speech, entries | right | false | another entry linked when the term is not listed |
|---|---|---|---|
| 10 | 79% (74 to 82) | 0 | .2% (0 to .5) |
| 50 | 80% (75 to 84) | 0 | 2.2% (.8 to 3.3) |
| 200 | 80% (75 to 83) | .1 (0 to .3) | 2.3% (1.2 to 3.3) |
| 500 | 78% (73 to 81) | .5 (.2 to 1.0) | 2.0% (.9 to 3.6) |
| 1,000 | 77% (72 to 80) | 0 | 1.1% (.4 to 2.0) |
| 3,000 | 75% (70 to 78) | .3 (0 to .7) | .9% (.3 to 1.7) |

- Weak kinds: people 58%, medicines in accented speech 24% (200 entries). Medicines are mostly lost in hearing.
- General medical terms (Eka) fall from 51% to 46% at 1,000 entries because parts of an entry no longer link.
- Labels corrected after looking: the first count called a link false when the entry was in fact said but missing from the labels.
  These figures leave such links out. The rule was not changed for that recount, but its settings for short and for long lists were
  chosen, on training-side clips, after this held-out set had been looked at, so it is not a blind test of those.

### Parity (40 reference clips: 12 held-out test sources x 3 + 4 LibriSpeech test-clean, 295 s)

| check | result |
|---|---|
| word pieces (SentencePiece BPE) | identical: 40 x 2 paths, and 37,442 distinct test-set words vs sentencepiece |
| trunk, word channel, every head's logits (fp32) | max abs diff / max(1, abs ref) 2.0e-5, cosine 1.0000000 |
| decoded tags (word classes, spans, labels, 0.5 decisions, events), fp32 | 21,913 / 21,913 identical (audio and text paths) |
| names linker, lists of 10 / 100 / 10,000 entries | 336 decisions (112 mentions x 3 lists) identical; 3 are exact ties between two entries with the same spoken form (either is right; not counted); p within 3.7e-6 |
| int8 tag layer | 125 / 21,910 decoded items differ (0.6 %) |
| float16 n-gram table | link decisions identical, p within 6.8e-5 |
| public API (`arc_at2_tag_words` / `arc_at2_tag_text`) | tags, intent and names records identical (`build/test_at2_api`) |
| streamed encoder (`[70,1]` ASR reference H + streamed words, `--enc-from`) | C vs PyTorch on the same inputs: 21,878 / 21,878 decoded identical, 324 link decisions identical |
| streamed vs offline pass (PyTorch, same tag layer) | words identical on 27 / 40 clips (the streamed tail drops final pieces on 13); there: word classes 2,239 / 2,244, link decisions 123 / 123; utterance labels 546 / 560 overall |

```bash
python tools/dump_at2_tags.py --model-code MODEL_CODE --asr final_asr.nemo --tag final_tag.pt --refset REFSET \
    --vocab names_vocab.json --out REF          # PyTorch reference dumps
build/test_at2_tags V2/tags REF [--spm words.jsonl] [--enc STREAMED_H_DIR]
build/test_at2_link V2/tags REF [--c-trunk]
build/test_at2_api V2 REF
```

Speed (CPU, 4 threads, x86-64 AVX2, a shared 48-core machine under load): the tag layer adds about 10-15 ms per
second of audio (RTFx ~70-100 on its own; int8 ~8.5 ms); linking costs 1-3 ms per mention for lists of 10-100 entries and ~9 ms for 10,000
(+ ~8 ms for the string snap); encoding a 10,000-entry list takes ~0.6 s, once.

## Calibration and steady live tags

With `calibration.json` in the model folder (`arc_at2_config.calibration`: 0 use when present, 1 require, -1 raw),
results are temperature-scaled per head and path, word tags need their calibrated p at or above the head's threshold,
heads that could not be validated on dev (toxicity, safety) never fire, and utterance labels abstain only with
`arc_at2_config.abstain = 1`. `arc_utt_head_raw` / `_thresholds` / `_shown` and `arc_utt_word_tag_p` expose the
values. TAGS / LIVE stream records go through a display policy (`src/arc_at2_live.c`: threshold, hysteresis with a
margin and a hold, words locked behind the live edge, utterance labels after N words or a pause; `raw_partial_tags`
turns it off). Fit, test numbers and the before / after of live flicker: [docs/at2_calibration.md](at2_calibration.md).
`build/test_at2_live` (in `make test`) checks the policy and the file parser without weights; `build/nft2/arc-at2-live-eval`
measures live stability headlessly.

## Live streaming: `arc_at2_stream_*`

One continuous audio stream, any chunk size. The ASR's front end runs incrementally and each encoder chunk runs as soon
as its mel frames are in (`src/arc_at2_asr.c`, `arc_at2_asr_stream_*`: one finished stream of a clip gives exactly
`arc_at2_asr_run`'s tokens); an utterance closes after `endpoint_ms` (640) without a new word, or at `max_utt_s`,
`arc_at2_stream_end_turn` or `_finish`; then the tag layer gets the utterance's frames (4 before the first word, 6 after
the last) and words, the linker its names list, and the Hindi head the trunk.

```c
arc_at2_stream_config c = {.lookahead = "70,6", .hindi = ARC_AT2_HINDI_LIVE, .on_output = cb, .user = u};
arc_at2_stream* s = arc_at2_stream_open(m, &c);   /* arc_at2_set_hindi(m, 1, ...) first for Hindi */
arc_at2_stream_push(s, pcm, n);                    /* PARTIAL, LIVE and FINAL records come from inside */
arc_at2_stream_finish(s);
arc_at2_stream_close(s);
```

| record | |
|---|---|
| `ARC_AT2_OUT_PARTIAL` | the open utterance's words so far (RNNT words are not revised; only the last can grow) |
| `ARC_AT2_OUT_LIVE` | every `live_every_s` of audio (hindi = LIVE or `live_tags`): provisional tags and names on the words so far; a greedy re-translation and its stable prefix (local agreement of two consecutive updates, never retracted) |
| `ARC_AT2_OUT_TAGS` | every chunk at 70,6 (400 ms at 70,1; `tags_every_ms`): tags, names and heads on the open utterance's words and frames so far, with per-word `stable` (same label for 2 consecutive updates, or ended >= 1 s before the live edge) |
| `ARC_AT2_OUT_FINAL` | the utterance's `arc_result` (words, tags, heads, names, `arc_utt_hindi`), beam-4 Hindi |

```bash
make ARC_ORT=/path/to/onnxruntime build/nft2/arc-at2-stream
build/nft2/arc-at2-stream V2 ../examples/example_synth.wav --threads 6 --int8 --hindi live --names ../examples/example_names.json --check
```

`--check` also streams the clip as one utterance and compares its words with `arc_at2_transcribe` (identical on
`example_synth.wav` at both lookaheads). Speed (Apple M-series, 6 threads, int8 bundle, Hindi per final): RTF 0.11 at
`70,6` and 0.23 at `70,1`, pushed as fast as possible.

## Hindi head: `arc_at2_hindi_*`

An utterance-level English -> Hindi translation that reads the model's own states (the per-word ASR pieces and the tag
trunk's CLS, word and audio states) at the end of each utterance. Two ONNX graphs run on ONNX Runtime (needs `ARC_ORT`):
the lexical bridge (4 layers, which also computes every decoder layer's cross-attention keys / values once) and one
decoder step with its self-attention cache (12 layers, d 1024, NLLB-200 target vocabulary pruned to 10,948 ids). The
generation loop (greedy, or beam 4 with length penalty and no-repeat 3-gram) and the detokeniser are libarc's C.

```bash
python c/tools/export_at2_hindi.py --ckpt final_tag.pt --pack <hindi pack> --out model/hindi --int8
make -C c ARC_ORT=/path/to/onnxruntime-linux-x64-1.23.2 build/nft2/test_at2_hindi
c/build/nft2/test_at2_hindi model/hindi <fixtures>      # fixtures: c/tools/dump_at2_hindi.py
```

Model folder and graph I/O: [docs/at2_contract.md](at2_contract.md#the-hindi-part-at2-c-hindi).

| | fp32 | int8 (8-bit weights) |
|---|---|---|
| `hindi_bridge.onnx` + `hindi_step.onnx` | 317 + 796 MB | 317 + 258 MB |
| CPU per sentence, 4 threads, greedy / beam 4 (x86, 50 test sentences) | 1.8 / 2.2 s | 0.7 / 1.3 s |
| chrF++ on the 150-sentence test set, greedy / beam 4 (PyTorch: 54.31 / 54.59) | 54.31 / 54.59 | 54.59 / 54.82 |

fp32 output is identical to PyTorch (ids and text) on 240 reference rows, greedy and beam 4.

### Known model limitations (v2 release checkpoint)

These come from the checkpoint and match PyTorch exactly; they are not libarc bugs.
- Tags are weaker on short, typed, out-of-domain text: entity labels land on function words, and intents can be spurious.
- The toxicity head (`tox`) over-fires, at about 0.5–0.8 on benign words. Keep its span threshold high, or leave it off by default, when you show `safety.toxicity.*` spans.

### v2 model folder

```
at2-v2-int8/                   arc_at2_create(dir)
  asr/      config.json, encoder.weights (int8, shared by encoder[_first]_70_{1,6}.onnx), decoder.onnx,
            joint_enc.onnx, joint_net.onnx, frontend.npz, tokens.txt, tokenizer.model     (ONNX Runtime)
  tags/     tags.json, tags.safetensors, linker.safetensors (fp16 n-gram table), tokenizer.model   (libarc C)
  hindi/    hindi_bridge.onnx, hindi_step.int8.onnx (or hindi_step.onnx, fp32), hindi_vocab.json,
            hindi_config.json                                                            (ONNX Runtime, optional)
  SHA256SUMS, MANIFEST.json     sizes, hashes and the checkpoints each part was exported from
```

`asr/` and `hindi/` need libarc built with `make ARC_ORT=...`. Without `asr/`, only `arc_at2_tag_text` and
`arc_at2_tag_words` work. A `hindi/` folder that holds only the int8 step graph uses it whatever `int8` says.

### v2 extras (opt-in) and speed

- `arc_at2_set_hindi(m, 1, &cfg, err, n)` loads `<v2>/hindi` and fills `arc_utt_hindi(r, i)` for every final.
  - With `cfg.num_placeholders` (on by default), every number of the words becomes a placeholder marker (`arc_at2_number_spans`): written digits as written; digits said one by one or in groups, with "oh", "double" and "triple", digit for digit (`code_at`); other spoken numbers from 100, with several parts or with decimals; 10 to 99 when the num head marks them. Numbers stay strings; none goes through a number type. A sentence without a number word takes the 1.8.3 path unchanged.
  - Up to 4 markers per pass. With more, the words are cut at sentence ends, commas or "and", "but", "then", "or", and translated in parts.
  - `arc_at2_number_check` then compares the numbers of both lines, both ways. If they differ, a second try marks small numbers and ordinals too; if that differs as well, there is no Hindi and `arc_utt_hindi_why` says so.
  - The tag layer reruns on the rewritten words, the decoder must emit every marker exactly once, and each marker is restored as written, or as a Hindi-style number for spoken ones (digits, or lakh / crore).
  - Code: `src/arc_at2_hnum.*`.
- `arc_at2_keep_trunk(m, 1)` keeps the tag trunk's rows, `[CLS | T audio | W words]` × 512, for `arc_utt_trunk`.
- `arc_at2_set_lookahead(m, "70,6")` picks the ASR chunking; the default is `asr/config.json`'s.
- `build/nft2/arc-at2 V2 --manifest set.jsonl [--lookahead 70,6] [--hindi [--int8]]` runs it end to end.

RTFx (audio s / wall s), 4 threads pinned to 4 cores, Threadripper 2970WX (AVX2), 11 reference clips, first one as warm-up:

| | [70,1] fp32 | [70,1] int8 | [70,6] fp32 | [70,6] int8 |
|---|---|---|---|---|
| ASR (`test_at2_asr`) | 0.53 | 0.92 | 1.74 | 2.63 |
| ASR + tags + names (`arc-at2`) | 0.58 | 0.90 | 1.73 | 2.69 |
| ... + Hindi, beam 4 | 0.48 | 0.78 | 1.14 | 1.81 |

int8 = dynamic-int8 ASR encoder, int8 tags, 8-bit Hindi step graph.
