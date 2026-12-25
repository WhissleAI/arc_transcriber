# Model notice: Arc Transcriber v2.0 weights (`at2-v2-int8`)

This notice covers the bundle `at2-v2-int8`, which `scripts/demo.sh` uses by default. 1step Arc Mini, Full and Large carry their own
notices in the [model repository](https://huggingface.co/WhissleAI/arc-transcriber): see `NOTICE` at its top and `NOTICE` or
`MANIFEST.json` in each model folder.

This repository holds code only. `scripts/fetch_model.sh at2-v2-int8` downloads the Arc Transcriber v2 int8 bundle
(listed with sizes and sha256 in [`models/at2-v2-int8.json`](models/at2-v2-int8.json)) from public links into
`${ARC_MODEL_HOME:-~/.cache/arc}/at2-v2-int8/`. The bundle's own `MANIFEST.json` records the source checkpoints and
their sha256.

## Licence

The bundle is licensed under **CC BY-NC 4.0 and the Whissle terms** in [LICENSE](LICENSE): **non-commercial use
only**; commercial use needs a separate written licence from Whissle Inc. Two of its parts are modified versions of
third-party models, which keep their own licences, as below. Whissle's parts (the tag layer, the names linker, the
utterance heads, the Hindi bridge and Whissle's changes to the base models) are under CC BY-NC 4.0 and the Whissle
terms.

## Third-party models

### Speech recognition (`asr/`): NVIDIA nemotron-speech-streaming-en-0.6b

- Source: [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b),
  Copyright (c) NVIDIA Corporation.
- Licence: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  Licensed by NVIDIA Corporation under the NVIDIA Open Model License.
- Changes: the cache-aware streaming FastConformer RNNT was fine-tuned by Whissle, exported to ONNX, and its encoder
  quantized to int8 (dynamic MatMul; the RNNT decoder and joint networks stay fp32). `asr/tokenizer.model` (also
  `tags/tokenizer.model`) is the model's SentencePiece BPE tokenizer (1024 pieces).

### Hindi line (`hindi/`): Meta NLLB-200-distilled-600M

- Source: [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), Copyright (c)
  Meta Platforms, Inc.
- Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial).
- Changes: the Hindi decoder is derived from NLLB-200's decoder and fed from Arc's speech encoder through a bridge
  Whissle trained (`hindi/hindi_bridge.onnx`); its vocabulary was pruned to 10,948 NLLB-200 pieces
  (`hindi/hindi_vocab.json`), and the step graph exported to ONNX and quantized to int8 (`hindi/hindi_step.int8.onnx`).

## Not included

No audio, transcripts or training data ship with the bundle. `examples/example_synth.wav`, used by the demo, is
synthetic speech (see [NOTICE](NOTICE)).
