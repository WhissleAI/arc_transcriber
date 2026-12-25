# libarc

Arc in C: one header, [`include/arc.h`](include/arc.h), and one library. Version 1.8.2, ABI 2
(`ARC_VERSION`, `ARC_ABI_VERSION`). To check that the library you run matches the header you compiled with, compare them with
`arc_version()` and `arc_abi_version()`.

| you have | use | read |
|---|---|---|
| 1step Arc Mini, Full or Large | `arc_at2_*` | [C API](../docs/v2/api-c.md), [developer guide](../docs/v2/README.md) |
| Arc v1 Mini | `arc_create`, `arc_stream_*` | [previous-generation calls](docs/v1.md) |
| Arc Transcriber Space | `arc_nft2_*` | [previous-generation calls](docs/v1.md#arc-transcriber-space-arc_nft2_) |

`arc_model_kind(dir)` tells you which kind a model folder is.

## Build

```bash
make -C c -j4 ARC_ORT=/path/to/onnxruntime      # into c/build/nft2/: every model
make -C c -j4                                   # into c/build/: libc only
make -C c shared ARC_ORT=/path/to/onnxruntime   # libarc.dylib or libarc.so, for Python and other languages
make -C c test                                  # unit tests, no weights needed
make -C c test ARC_ORT=... AT2=/path/to/model   # also checks a downloaded 1step Arc model
```

`ARC_ORT` is the absolute path of an unpacked [ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases), or
`$(brew --prefix onnxruntime)` on macOS.

| built without ONNX Runtime | works |
|---|---|
| 1step Arc Mini: transcript, tags, streams | yes |
| 1step Arc Mini: Hindi | no |
| 1step Arc Full and Large: audio | no |
| any 1step Arc model: typed text, or another recogniser's words | yes |
| Arc v1 Mini | yes |
| Arc Transcriber Space | no |

## Link it

```bash
cc app.c -Ic/include c/build/libarc.a -lm -pthread -o app                                    # without ONNX Runtime
cc app.c -Ic/include c/build/nft2/libarc.a -L$ORT/lib -lonnxruntime -Wl,-rpath,$ORT/lib -lm -pthread -o app
```

Examples, built by `make`: [`examples/at2_live.c`](examples/at2_live.c) (1step Arc, live audio from stdin) and
[`examples/nft2_app.c`](examples/nft2_app.c) (Arc Transcriber Space).

## Tools

| command | does |
|---|---|
| `arc-at2 MODEL file.wav [--hindi]` | 1step Arc: transcript and tags of a file |
| `arc-at2-stream MODEL file.wav [--names FILE] [--lookahead 70,1]` | 1step Arc: the file as a live stream |
| `arc-transcribe`, `arc-stream`, `arc-score` | Arc v1 Mini |
| `arc-nft2` | Arc Transcriber Space |
| `arc-parity`, `arc-trim`, `arc-at2-live-eval` | checks and maintenance |

`MODEL` is a folder, or a name from [`models/`](../models/) that `scripts/fetch_model.sh` has downloaded.

## Layout

| path | what |
|---|---|
| `include/arc.h` | public API |
| `src/arc_api.c`, `arc_engine.*`, `arc_link.*` | engine, transcript, heads and read-outs, names and numbers |
| `src/arc_moon.*`, `arc_tok.*`, `arc_align.*` | Moonshine encoder / decoder, tokenizer, word times |
| `src/arc_lm.*` | n-gram LM (ARCLM1 loader, shallow fusion); libc only |
| `src/arc_nft2*` | Arc Transcriber Space; `arc_nft2_be.h` is its encoder backend interface |
| `src/arc_at2*` | 1step Arc: public calls (`arc_at2.c`), tag layer, names linker, SentencePiece BPE |
| `src/arc_at2_hindi.c` | 1step Arc Hindi head (ONNX Runtime graphs, C generation loop and detokeniser) |
| `src/arc_store.*`, `arc_kernels.c`, `arc_weights.c` | weights, 4-bit kernels (AVX2 / NEON), thread pool |
| `tools/` | CLI tools and the reference dumpers / comparers used for parity |
| `tests/` | unit tests and fixtures |

Going deeper: [how the 1step Arc runtime works](docs/at2_internals.md), [model file format](docs/at2_contract.md),
[calibration and steady live tags](docs/at2_calibration.md).

## Licence

Part of arc_transcriber: CC BY-NC 4.0 plus the Whissle terms in [LICENSE](../LICENSE). Moonshine-streaming-tiny inside
`mini/` is MIT; the metaphone in `src/arc_ntext.c` follows jellyfish (MIT, see [NOTICE](../NOTICE)).
