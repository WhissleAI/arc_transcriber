# Arc Transcriber v2 in libarc: the ASR contract (`at2-c`)

What the ASR part of libarc gives the tag part and the Hindi part. Owner: the ASR part (`at2-c-asr`). If you need a
change, say so on the `at2-c` branch and it will be made here first, then in code.

Status: v1.2 (tail padding + `T_audio`; tokenizer: SPM-BPE, owned by the tag part). Shapes are fixed by the checkpoint; the C names are the planned ones and may still be renamed, but the
data will not change.

## Model

- Cache-aware streaming FastConformer RNNT (from nemotron-speech-streaming-en-0.6b, fine-tuned):
  24 layers, d_model 1024, 8 heads, rel-pos attention, `chunked_limited` with left context 70, causal depthwise conv
  (kernel 9), `dw_striding` subsampling x8 (one encoder frame = 80 ms).
- Front end: 128 log-mel bins, 16 kHz, n_fft 512, window 400 (Hann, symmetric, centred in 512), hop 160,
  pre-emphasis 0.97, |STFT|^2, `log(fb @ p + 2^-24)`, no normalisation, no dither at inference,
  `stft_center` with zero padding. Streamed mel frames: the preprocessor's valid length, `n // 160`
  (not the masked extra STFT frame NeMo's `CacheAwareStreamingAudioBuffer` also feeds).
- End of utterance: `tail_pad_s` (config, 0.5 s) of silence is appended before streaming. Without it the stream
  drops the short last chunk and the last word or two (13 of 40 reference clips lost words or final punctuation);
  with it the last words get their lookahead (the streamed transcript is then often *better* than the offline pass,
  which has no right context at the end).
- RNNT: SentencePiece vocabulary of 1024 pieces, blank = 1024 (so 1025 logits). Prediction net: embedding 640,
  2-layer LSTM 640. Joint: `enc 1024 -> 640`, `pred 640 -> 640`, ReLU, `640 -> 1025`. Greedy, at most 10 symbols per
  encoder frame.
- One weight set serves two lookaheads (the attention context is a graph-time constant):

| lookahead | chunk | first chunk (mel frames in) | later chunks (mel frames in) | encoder frames out per later chunk |
|---|---|---|---|---|
| `[70,1]` | 160 ms | 9 (no pre-encode cache) | 9 cached + 16 new | 2 |
| `[70,6]` | 560 ms | 49 (no pre-encode cache) | 9 cached + 56 new | 7 |

The first chunk runs a separate graph (`encoder_first_*`, `drop_extra_pre_encoded` 0); later chunks drop 2 extra
pre-encoded frames inside the graph. This is NeMo's `CacheAwareStreamingAudioBuffer(pad_and_drop_preencoded=False)`
behaviour, as in the reference loop.

## Model folder (`asr/`, not in git)

```
asr/
  config.json                 front end, dims, per-lookahead chunking (below)
  encoder.weights             every encoder initializer, fp32 (or int8 in asr_int8/); shared by the four graphs
  encoder_first_70_1.onnx  encoder_70_1.onnx
  encoder_first_70_6.onnx  encoder_70_6.onnx
  decoder.onnx                prediction net step: y [1,1] int64, h, c [2,1,640] -> g [1,640] (joint.pred applied), h_out, c_out
  joint_enc.onnx              enc [1,T,1024] -> f [1,T,640]
  joint_net.onnx              f [N,640], g [N,640] -> logits [N,1025]   (relu(f + g) -> linear; no softmax)
  frontend.npz                window.npy [400], fb.npy [128,257] (copied from the NeMo preprocessor)
  tokens.txt                  "<piece> <id>" x 1024, then "<blk> 1024"
  tokenizer.model             the SentencePiece model (needed to re-tokenise words, see below)
```

`config.json` keeps the nft2 keys (`n_layers`, `d_model`, `n_mels`, `last_channel_cache_size`, `conv_cache`,
`pred_hidden`, `pred_rnn_layers`, `joint_hidden`, `vocab_size`, `blank_id`, `max_symbols_per_frame`, ...) and adds

```json
"lookaheads": {
  "70,1": {"graph": "encoder_70_1.onnx", "first_chunk_graph": "encoder_first_70_1.onnx",
           "first_chunk_frames": 9, "shift_size_frames": 16, "pre_encode_cache_size": 9, "valid_out_len": 2},
  "70,6": {"graph": "encoder_70_6.onnx", "first_chunk_graph": "encoder_first_70_6.onnx",
           "first_chunk_frames": 49, "shift_size_frames": 56, "pre_encode_cache_size": 9, "valid_out_len": 7}
},
"default_lookahead": "70,1"
```

## Encoder graph I/O (both graphs, both lookaheads)

| name | shape | dtype | |
|---|---|---|---|
| in `audio_signal` | [1, 128, n] | f32 | mel frames, channel-major |
| in `length` | [1] | i64 | n |
| in `cache_last_channel` | [1, 24, 70, 1024] | f32 | attention cache; zeros at utterance start |
| in `cache_last_time` | [1, 24, 1024, 8] | f32 | conv cache; zeros at utterance start |
| in `cache_last_channel_len` | [1] | i64 | 0 at utterance start |
| out `outputs` | [1, 1024, k] | f32 | encoder frames of this chunk |
| out `encoded_lengths` | [1] | i64 | k valid |
| out `cache_last_channel_next`, `cache_last_time_next`, `cache_last_channel_next_len` | as the inputs | | feed back |

Per-utterance state in C: the two caches + the length (`arc_nft2_cache`: 24*70*1024 + 24*1024*8 floats = 7.7 MB),
the last 9 mel frames (pre-encode cache), the RNNT prediction state (h, c: 2*2*640 floats), the last emitted token.

## What downstream parts receive

One object per utterance (C: `arc_at2_hyp`, header `c/src/arc_at2_asr.h`; Python reference dumps: the same fields in
`<uid>.npz` + `asr_ref.jsonl`):

| field | shape / type | meaning |
|---|---|---|
| `H` | [T, 1024] f32, time-major | final encoder output (after layer 24's `norm_out`), all chunks concatenated. **This is `enc` for the TagLayer** (transpose to (1, 1024, T); `enc_len = T`). |
| `T` | int | encoder frames incl. the tail padding's; frame t covers [t*80, (t+1)*80) ms of the input |
| `T_audio` | int | frames covering the clip: the full-sequence encoder length of `n // 160` mel frames (3 x `L // 2 + 1`); **the TagLayer gets `H[:T_audio]`**, the same length as the offline pass |
| `ids` | [n_tok] i32 | greedy RNNT piece ids (0..1023), in emission order |
| `frames` | [n_tok] i32 | encoder frame of each piece |
| `logp` | [n_tok] f32 | log softmax of the emitted piece under the joint (confidence) |
| `words` | [n_words] | `text` (UTF-8, `▁` removed), `p0, p1` (piece span [p0, p1) into `ids`), `start = frames[p0]*0.08`, `end = (frames[p1-1]+1)*0.08` s, clamped to the clip's duration |
| `text` | UTF-8 | words joined by one space = NeMo's hypothesis text |

Word boundaries: a piece starting with `▁` (U+2581) opens a word; other pieces continue it. A leading-`▁`-only piece
(`▁` alone) opens a word whose text comes from the next pieces. Empty words are dropped.

### For the tag part
- `enc` = `H` (streamed, cache-aware). Note: the PyTorch evaluation feeds the TagLayer an **offline** masked encoder pass
  at `[70,1]` (`encoder(audio_signal, length)`), not the streamed one. The two differ slightly (cache-aware streaming
  vs full-sequence with the chunked-limited mask); the ASR parity report gives the max abs diff / cosine between them
  on the reference set so you can judge. libarc only computes the streamed `H`.
- `pieces` for the word channel are **not** the RNNT pieces: the TagLayer's `pieces_for` tokenises each word alone with the
  ASR SentencePiece (`text_to_ids(word)`), pad id = `n_tok` (1024). Usually identical to `ids[p0:p1]`, not always.
  The tokenizer is SentencePiece **BPE** (nmt_nfkc, add_dummy_prefix, no byte fallback), not unigram, so nft2's
  unigram Viterbi does not apply. The tag part owns an exact SPM-BPE word encoder in C (`c/src/arc_at2_spm.c`,
  verified against sentencepiece); libarc's `arc_at2_word_pieces(asr, word, out, cap)` calls it, so there is one
  tokenizer implementation.

### For the Hindi part
- The same `ids` / `words` / spans, and `H` if the bridge needs frames. If the bridge consumes re-tokenised word pieces
  (as the TagLayer does), use `arc_at2_word_pieces` (the tag part's SPM-BPE encoder).

## Reference set and dumps

- Utterances: the shared reference set (40 clips, 295 s: 12 held-out test sources x 3 + 4 LibriSpeech test-clean),
  kept outside the repo.
- ASR reference dumps (PyTorch/NeMo streaming at both lookaheads), one folder per lookahead (`ref_70_1/`, `ref_70_6/`):
  `asr_ref.jsonl` (uid, text, ids, frames, words with spans and times) and `<uid>.npz` (`H` [T,1024] f32, `H_offline`
  [T,1024] for the TagLayer comparison, `mel` [F,128]).

## Parity targets (ASR)

- Encoder per chunk: max abs diff and cosine vs NeMo `cache_aware_stream_step`; caches likewise.
- Greedy tokens and transcripts identical (fp32) on all 40 clips, at both lookaheads; C vs Python vs PyTorch.
- int8: size, CPU RTFx (4 threads) at both lookaheads, WER delta on the reference set and LibriSpeech test-clean.
