# arc_transcriber

Inference code, a CLI and a C library for **Arc**, a streaming audio model that returns a tagged transcript and
read-outs every 100 ms.

## Run Arc Transcriber v2 locally (5 minutes)

Live English words with tags, linked names, utterance heads and a Hindi line, in your browser, from a C server on your
own machine. Nothing leaves it.

**You need:** macOS on Apple silicon, or Linux (x86_64 or arm64); a C compiler, `make` and `curl`
(`xcode-select --install` on macOS, `sudo apt-get install build-essential curl ca-certificates` on Debian / Ubuntu);
about **1.7 GB** of disk for the model. ONNX Runtime comes from Homebrew if you have it (`brew install onnxruntime`),
else the script downloads the official 1.32.0 release into `third_party/` (sha256-pinned). Node 22+ only for the
optional headless check.

```bash
git clone https://github.com/WhissleAI/arc_transcriber && cd arc_transcriber
scripts/demo.sh            # builds, downloads + verifies the model (once), starts the server, prints the URL
```

The first run takes about a minute and a half on a fast connection (mostly the 1.63 GB download); later runs start in
seconds. Open the printed URL (`http://127.0.0.1:8090/`, or the next free port), press the mic or "stream a sample".
`scripts/demo.sh stop` stops it; `status`, `restart` and `logs` do what they say.

- **Model:** `scripts/fetch_model.sh at2-v2-int8` downloads the 22 files (1.63 GB) from public links into
  `~/.cache/arc/at2-v2-int8/` (`ARC_MODEL_HOME` to move it), checks each file's sha256, resumes after an interruption
  and skips what is already verified. The list is [`models/at2-v2-int8.json`](models/at2-v2-int8.json); no weights
  are in git. `arc-serve --model at2-v2-int8` and `arc-at2 at2-v2-int8 file.wav` take the name and find the cache
  (`ARC_AUTO_FETCH=1` fetches on first use).
- **Options:** `ARC_PORT=8091`, `ARC_LOOKAHEAD=70,1` (160 ms chunks, lower latency), `ARC_HINDI=off`,
  `ARC_THREADS=N`, `ARC_ORT=/path/to/onnxruntime`.
- **Speed** (Apple M-series, 6 performance cores, int8, streaming `examples/example_synth.wav` at real-time pace, with
  Hindi): real-time factor about **0.16** at 560 ms chunks (`70,6`, the default) and **0.31** at 160 ms (`70,1`);
  end-of-utterance latency about 0.6 s and 0.35 s. Details: [deploy/README.md](deploy/README.md#arc-transcriber-v2).
- **Known limitations:** tags on typed or very short text are weaker than on natural speech; the toxicity head is off
  by default (it over-fires; the page has a switch); one live stream at a time (each engine holds about 1.4 GB);
  English in, English + Hindi out.
- **Weights licence:** non-commercial (CC BY-NC 4.0 + the Whissle terms). The ASR is derived from NVIDIA
  nemotron-speech-streaming-en-0.6b (NVIDIA Open Model License) and the Hindi decoder from Meta
  NLLB-200-distilled-600M (CC BY-NC 4.0): see [MODEL_NOTICE.md](MODEL_NOTICE.md).

## What you get

- A **transcript with inline tags** on names, numbers and entities, plus a written form ("2:30 p.m.", "$45").
- **Names linked to your own list**, and **numbers with values** (scores, clocks, money, dates, durations).
- **Speakers and roles**, per-utterance **intents and acts**, and **device-directed** speech.
- **Sound and channel events**: silence, telephone audio, clipping, degraded audio.
- The same output from Python (`arc_audio`), a dependency-free C library (`libarc`) and an HTTP / WebSocket server.

## Models

| model | `--backbone` | download | runs on | use it for |
|---|---|---|---|---|
| **Arc Mini** | `mini` (default; alias `edge`) | about 71 MB | CPU; GPU optional | apps, laptops, on-device, lowest latency |
| **Arc Transcriber** (full) | `full` (aliases `parakeet`, `server`) | about 77 MB + NVIDIA Parakeet-TDT 0.6B v2 encoder (about 2.5 GB) | GPU recommended; CPU for files | best transcript and name accuracy |
| **Arc Transcriber Space** | `nft2` | separate repo, see [docs/SPACE.md](docs/SPACE.md) | CPU (int8 ONNX) | voice apps about the Moon and space flight |

English, 16 kHz mono (other rates are resampled). Weights download on first use. Arc Transcriber (full) runs on NVIDIA
GPUs through the Python package (`--device cuda`; recommended for servers and batch); Arc Mini runs on CPU on-device and
can use a GPU too. Only the C library (libarc) and its server image are CPU-only today.

## Quickstart

```bash
pip install git+https://github.com/WhissleAI/arc_transcriber
hf auth login        # once: accept the terms at https://huggingface.co/WhissleAI/arc-v1.1 first (approval is automatic)
arc-transcribe examples/example_synth.wav --domain nba --names examples/example_names.txt
```

Output, one line per utterance:

```
[   2.40-   7.00] S1: [Marcus Delaney](name: Marcus Delaney) brings the ball up the floor fourth quarter, [three minutes](duration: 180 s) left.
[  15.40-  19.40] S1: That puts the Harbor City Hawks ahead, [102 to 98.](score: 102-98)
```

Python:

```python
from arc_audio import Arc

arc = Arc.from_pretrained("WhissleAI/arc-v1.1", backbone="mini", device="cpu", threads=4)
out = arc.predict("game.wav", domain="nba", names=["Marcus Delaney", "Harbor City Hawks"])
for n in out["names"]:
    print(n["heard"], n["entity"], n["state"])
```

Requirements: Python 3.10+, torch 2.1+, transformers 5.19+. Extras: `[live]` (microphone, live external ASR),
`[integrations]` (cloud recognisers), `[space]` (Arc Transcriber Space), `[test]`.

## Documentation

| doc | covers |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | CLI options, Python API, streaming, output schema, device-directed scores, written form, external ASR |
| [docs/SPACE.md](docs/SPACE.md) | Arc Transcriber Space: names lists, live events, echo, room read-outs |
| [docs/NAMES_LISTS.md](docs/NAMES_LISTS.md) | how to build names lists |
| [docs/PORTING.md](docs/PORTING.md) | running Arc on other runtimes (ONNX Runtime, MLX, Core ML), parity checks |
| [docs/README.md](docs/README.md) | all docs |

## Deployment

| where | folder | what |
|---|---|---|
| C / C++ apps | [c/](c/README.md) | libarc: one header, no Python, runs Arc Mini and Arc Transcriber Space |
| Hosted service | [deploy/](deploy/README.md) | `arc-serve`: OpenAI-compatible HTTP, WebSocket, distroless image (CPU) |
| NVIDIA GPU server | [deploy/](deploy/README.md#gpu-image-nvidia-cuda) | Arc Transcriber (full) on CUDA: same HTTP routes, Python server, CUDA image |
| Cloud platforms | [deploy/platforms/](deploy/platforms/README.md) | SageMaker / AWS Marketplace, Snowflake, Hugging Face, NVIDIA NIM: status and checklists |
| Raspberry Pi | [raspberry-pi/](raspberry-pi/README.md) | Arc Mini on a Pi 4 or 5 |
| macOS / Android | [macos/](macos/README.md) | Arc with the OS's on-device recogniser |
| Cloud ASR | [arc_audio/integrations/](arc_audio/integrations/README.md) | Arc read-outs on Deepgram, AssemblyAI or Speechmatics words |

## Tests

```bash
pip install "arc-transcriber[test] @ git+https://github.com/WhissleAI/arc_transcriber"
pytest -q                          # Arc Mini on CPU; skipped when offline
ARC_TEST_PARAKEET=1 pytest -q      # also Arc Transcriber (full)
```

More test options are in [docs/USAGE.md](docs/USAGE.md#tests).

## Licence

Code: CC BY-NC 4.0 plus the Whissle terms in [LICENSE](LICENSE), non-commercial use only. Weights: Arc weights
CC BY-NC 4.0 under the same terms; the modified Moonshine Streaming tiny model is MIT; Arc Transcriber (full) uses
NVIDIA Parakeet-TDT 0.6B v2 (CC-BY-4.0), downloaded from NVIDIA's repository. Arc Transcriber v2's weights: see [MODEL_NOTICE.md](MODEL_NOTICE.md). See [NOTICE](NOTICE).

- **Commercial use** (in a product or service, paid or hosted services, business use, or commercial use of outputs)
  needs a separate written licence from Whissle Inc.: ksingla@whissle.ai, https://whissle.ai.
- Whissle Inc. owns Arc and keeps all rights not expressly granted; the public licences do not limit its own use of Arc
  or its right to license Arc on other terms. No patent or trademark rights are granted; "Whissle", "Whissle Arc",
  "Arc Mini" and "Arc Transcriber" are Whissle Inc. trademarks.
- Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) (includes a licence grant that lets Whissle Inc. relicense them).

## Links

- Model weights, model card and benchmarks: https://huggingface.co/WhissleAI/arc-v1.1
- Arc Transcriber Space: https://huggingface.co/WhissleAI/arc-transcriber-space
- Arc Tagger (text tagging, pairs with Arc): https://github.com/WhissleAI/arc-tagger-c
- SDKs: https://whissle.ai/sdks
- Bugs: [Issues](../../issues)
