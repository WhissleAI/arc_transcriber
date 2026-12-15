# Arc as a hosted service (`deploy/`)

`arc-serve` runs **Arc Mini** through libarc ([`c/`](../c/README.md)) behind a small HTTP + WebSocket server in C. No
Python, no ONNX Runtime, no network access at run time. One binary, one image, the same contract on every platform.
Built with ONNX Runtime it also serves **Arc Transcriber v2** (live words, v2 tags, linked names, utterance heads and a
Hindi line): see [Arc Transcriber v2](#arc-transcriber-v2).

| route | what |
|---|---|
| `POST /v1/audio/transcriptions` | OpenAI-compatible, plus Arc's fields: word times, inline tags, linked names, number values, utterance tags, events, speakers |
| `WS /v1/realtime` | streaming: 16 kHz PCM16 in; partials, endpoints, finals, settled tags, events out |
| `GET /health`, `/v1/health/live`, `/v1/health/ready` | liveness and readiness |
| `GET /v1/models`, `/v1/models/{id}` | the loaded model (OpenAI list shape) |
| `GET /ping`, `POST /invocations`, `GET /execution-parameters` | Amazon SageMaker's container contract |
| `POST /v1/snowflake/transcribe` | Snowflake service-function rows |
| `POST /v1/tags`, `POST /v1/snowflake/tags` | combined image only: Arc Tagger |

The contract is in [`openapi.yaml`](openapi.yaml) (the Snowflake row routes are described in
[platforms/snowflake/](platforms/snowflake/README.md)). Platform guides and marketplace status:
[`platforms/`](platforms/README.md).

## Run Arc Transcriber v2 locally (5 minutes)

From the repository root, on macOS (Apple silicon) or Linux (x86_64, arm64) with a C compiler, `make` and `curl`, and
about 1.7 GB free:

```bash
scripts/demo.sh            # ONNX Runtime (Homebrew, else the official release into third_party/), build, model, server
scripts/demo.sh stop       # also: status, restart, logs
```

It builds `deploy/build/arc-serve` with ONNX Runtime, downloads and verifies the `at2-v2-int8` bundle once
([`scripts/fetch_model.sh`](../scripts/fetch_model.sh), into `~/.cache/arc/at2-v2-int8/`), and starts
`arc-serve --host 127.0.0.1` on port 8090 (or the next free one) with the demo page and the samples; it prints the URL
and a headless check. PID file and log: `deploy/build/demo/`. Env: `ARC_PORT`, `ARC_LOOKAHEAD`, `ARC_HINDI`,
`ARC_THREADS`, `ARC_ORT`, `ARC_MODEL_HOME`. `--model at2-v2-int8` (a name from [`models/`](../models/)) resolves to that
cache; with `ARC_AUTO_FETCH=1` a missing model is fetched on first use. Speed, options and the stream protocol:
[Arc Transcriber v2](#arc-transcriber-v2). Weights licence: [MODEL_NOTICE.md](../MODEL_NOTICE.md) (non-commercial).

## Quick start

```bash
make -C deploy -j2                                   # deploy/build/arc-serve (builds libarc first)
ARC_MODEL_DIR=/path/to/arc-v1.1/mini deploy/build/arc-serve
curl -s localhost:8080/v1/audio/transcriptions -F file=@examples/example_synth.wav \
     -F names=@examples/example_names.json -F domain=nba -F response_format=verbose_json
```

OpenAI SDKs work unchanged (`base_url="http://host:8080/v1"`). Arc's fields come with `response_format=verbose_json`;
Arc's inputs (`names`, `domain`, ...) are ordinary form fields.

## Request options

Form fields, query parameters, JSON keys (with base64 `audio`), or SageMaker custom attributes
(`domain=nba;response_format=text`).

| option | default | |
|---|---|---|
| `file` | | WAV (any bit depth, channels, rate: resampled to 16 kHz mono) or raw PCM16 (`audio/pcm`, `sample_rate=`) |
| `response_format` | `json` | `json`, `text`, `verbose_json`, `srt`, `vtt`, `arc_json` (arc_audio's keys) |
| `names` | | names list: JSON array of strings or `{name, kind, group, aliases}`, or newline / comma separated |
| `prompt`, `terms`, `topic` | | decoder context: earlier text, vocabulary, topic |
| `domain` | `unknown` (`ARC_DOMAIN`) | `assistant`, `meeting`, `talk`, `news`, `nba`, `nfl`, `nhl`, `soccer`, `cricket`, `esports`, ... |
| `language` | | only `en`; anything else is refused with 400 |
| `events`, `words`, `trunk`, `link_names`, `numbers` | `true` | switch read-outs off to save time |
| `diarization` | `auto` | `auto` (by domain), `slots`, `fused`, `voice` |
| `one_utterance` | `false` | decode the clip as one utterance |
| `beams` | 4 | beam width (1 = greedy) |
| `lm_weight` | `ARC_LM_WEIGHT` | n-gram LM weight for this request, 0-4 (0 = off); needs `ARC_LM` |

Errors use OpenAI's envelope `{"error": {"message", "type", "code"}}`.

## Realtime

```
ws://host:8080/v1/realtime?domain=assistant&partials=400&events=1
-> binary PCM16 frames, or {"type":"input_audio_buffer.append","audio":"<base64>"}
-> {"type":"session.update","session":{"names":[...],"prompt":"..."}}  {"type":"input_audio_buffer.commit"}  {"type":"input_audio_buffer.finish"}
<- session.created, transcript.partial, transcript.endpoint, transcript.final, transcript.tags, event, frame, session.closed, error
```

Finals carry `speaker`; `session.closed` carries the stream's speakers and diarization. Names and numbers are not
linked in streams: use the file route for that.

## Arc Transcriber v2

A v2 model folder (`asr/`, `tags/`, `hindi/`; `arc_model_kind` tells it from Arc Mini) switches the server to libarc's
`arc_at2_*` API. The routes and envelopes stay the same; v2 adds fields (marked "v2" in [`openapi.yaml`](openapi.yaml)).

```bash
make -C deploy ARC_ORT=/path/to/onnxruntime      # libarc's ONNX Runtime build (its include/ and lib/)
deploy/build/arc-serve --host 127.0.0.1 --port 8090 --model at2-v2-int8 \
    --static deploy/demo --samples examples          # the live demo page at http://127.0.0.1:8090/
node deploy/demo/stream_wav.mjs examples/example_synth.wav --url ws://127.0.0.1:8090/v1/realtime \
    --names examples/example_names.json              # headless check: finals, tags, names, Hindi, RTF, latency
```

- **Realtime** (`WS /v1/realtime`): the cache-aware ASR runs as audio arrives (`lookahead=70,6`: 560 ms chunks, the
  default; `70,1`: 160 ms, lower latency, about twice the compute). An utterance closes after `endpoint_ms` (640)
  without a new word; then the tag layer, the names linker and the Hindi head run on it. `transcript.partial` carries
  the words so far; `transcript.final` carries the words with times and inline tags, `tags`, `intent`, `act`,
  `names`, `events`, `heads` (every utterance head: emotion, topic, role, ...) and `hindi`.
- **Tags as it happens**: `transcript.partial_tags` runs the tag layer and linker on the open utterance's streamed
  frames and words every chunk at `70,6` (every 400 ms at `70,1`; `partial_tags_ms`): per-word tags and spans with
  `stable`, name links, and the utterance heads (intent, act, emotion, topic), tentative until the final. About 11 ms
  per update on the Mac below. A display policy keeps them steady (c/docs/at2_calibration.md): tags only at or above
  their calibrated threshold, a shown label changes only when another beats it by `hold_margin` for `hold_updates`
  updates, words `commit_s` behind the live edge lock, utterance labels wait for `utt_min_words` words or a pause
  (`heads.<h>.shown`). `partial_tags_raw=1` shows the raw read-outs.
- **Calibration**: with `calibration.json` in the model folder, results are calibrated (temperature-scaled
  probabilities, per-head thresholds, `words[].tag_p`; toxicity and the safety labels are off in the v2 release, and
  utterance labels below their threshold abstain). `calibrated=false` per request or `--uncalibrated` / `ARC_CALIBRATED=0`
  for the server gives the raw model.
- **Hindi**: `hindi=final` (default) translates each final utterance (beam 4). `hindi=live` also re-translates the
  open utterance every `hindi_every` s (1.0, greedy) and sends `transcript.live` with `hindi.text` and `hindi.stable`,
  the prefix two consecutive re-translations agreed on (local agreement 2); the stable part only grows, and the final
  translation replaces both. `hindi=off`.
- **Names**: `session.update` `{"session": {"names": [...]}}` (strings or `{name, kind, aliases}`), or `?names=`.
  Entity spans are linked to the list (`names[].entity`, `state`, `via`).
- **Speaker focus** (Speechmatics calls theirs Speaker Lock): `speaker_focus=main` keeps the dominant talker and
  quiets a quieter one in the background (a TV, a second person in the room). `speaker_focus_action=ignore` (default)
  gates the audio before the ASR, so the background talker's words are not transcribed; `retain` leaves the audio and
  marks each word `focus: "main" | "background"`. `off` (default) changes nothing. Per request, as a realtime query
  parameter, or mid-session: `session.update` `{"session": {"speaker_focus": "main", "speaker_focus_action": "retain"}}`.
  It is a level gate (frames more than `speaker_focus_margin_db`, 12, under the main talker's level), not speaker
  identity: the v2 model has no speaker embedding or diarization yet. It drops the other talker's words where the
  main talker is silent, not words said over the main talker; live it is causal (a talker heard before the main one
  is not gated). `speaker_focus=enrolled` (a caller voiceprint) is not available yet. Experimental: on AN4 with a
  second talker 8 dB under it lifts alphanumeric exact match 24.8% -> 28.2% but costs 1.2 points on the clean clips
  and 0.4 WER points on public audio ([c/docs/speaker_focus.md](../c/docs/speaker_focus.md)), so it is off by default.
- **Batch** (`POST /v1/audio/transcriptions`, `json` / `text` / `verbose_json`): the file goes through the same
  stream, so long clips come back as several segments with the same v2 fields.
- Threads: `ARC_THREADS` / `--threads`; on Apple silicon the default is the performance cores. `ARC_WORKERS`
  defaults to 1 for v2 (one live session at a time; each engine holds about 1.4 GB).

| variable / flag | default | |
|---|---|---|
| `ARC_LOOKAHEAD`, `--lookahead` | `70,6` | the lookahead the engines open with (a session asking for the other reloads the ASR, about 1 s) |
| `ARC_HINDI`, `--hindi` | `int8` | `int8`, `fp32` (if the folder has the fp32 step graph) or `off` |
| `ARC_STATIC_DIR`, `--static` | | files served at `/` (the demo page, [`demo/`](demo/)); without it `GET /` answers the service JSON |
| `ARC_SAMPLES_DIR`, `--samples` | | WAV / names files served at `/samples/` (the demo's "stream a sample") |

Measured on an Apple M-series Mac (arm64, 6 performance-core threads, int8 bundle, ONNX Runtime 1.32), streaming
`examples/example_synth.wav` (30.8 s) through the WebSocket at real-time pace:

| lookahead | Hindi | real-time factor | end-of-utterance latency (from the last word's RNNT time / from the end of speech) |
|---|---|---|---|
| `70,6` (560 ms) | final | 0.16 | 0.59 s / 0.78 s |
| `70,6` | live, every 1 s | 0.22 | 0.57 s / 0.77 s |
| `70,1` (160 ms) | final | 0.31 | 0.33 s / 0.56 s |
| `70,1` | live, every 1 s | 0.38 | 0.35 s / 0.58 s |

Tags are the model's own read-out: best on natural speech, weaker on short or out-of-domain text; the toxicity head
over-fires (the demo hides its spans unless switched on).

## Configuration

| variable | default | |
|---|---|---|
| `PORT`, `HOST` | `8080`, `0.0.0.0` | SageMaker requires 8080 |
| `ARC_MODEL_DIR` | first of `/opt/ml/model`, `/repository`, `/opt/arc/model` (or their `mini/`) | the Arc Mini folder |
| `ARC_MODEL_ID` | `arc-mini` | the id responses report |
| `ARC_WORKERS` | 2 (v2: 1) | engines (concurrent requests or sessions); weights are shared |
| `ARC_THREADS` | cores / workers | threads per engine |
| `ARC_MAX_AUDIO_S` | 900 | longest clip (memory grows with length: about 1 GB for 8 minutes) |
| `ARC_MAX_BODY_MB`, `ARC_QUEUE_TIMEOUT_S` | 100, 60 | |
| `ARC_FILE_ROOT` | | Snowflake: a mounted stage for file-path rows |
| `ARC_MAX_CONNECTIONS`, `ARC_ACCESS_LOG` | 64, 1 | |
| `ARC_LM`, `ARC_LM_WEIGHT`, `ARC_LM_TOPK` | none, 0.3, 16 | an n-gram LM every engine fuses ([N-gram LM](../docs/USAGE.md#n-gram-lm)); flags `--lm`, `--lm-weight`. One copy in memory however many workers |

## Images

```bash
# weights mounted by the platform (SageMaker /opt/ml/model, Hugging Face /repository)
docker buildx build --platform linux/amd64,linux/arm64 -f deploy/Dockerfile --target runtime -t arc-transcriber:0.1.0 .
# weights inside the image (Marketplace, Snowflake)
HF_TOKEN=hf_... deploy/fetch_weights.sh mini
docker buildx build --platform linux/amd64,linux/arm64 -f deploy/Dockerfile --target bundled -t arc-transcriber:0.1.0-mini .
```

- Runtime base: `gcr.io/distroless/cc-debian12:nonroot` (no shell, no package manager), uid 65532, read-only weights.
  `HEALTHCHECK` is the binary itself.
- One build serves amd64 and arm64: libarc picks AVX2 or NEON kernels at run time.
- **CPU only.** libarc has no GPU code. For an NVIDIA GPU use the [GPU image](#gpu-image-nvidia-cuda).
- Other weights in the Arc Mini folder format work with the same image (`--build-arg WEIGHTS=... --build-arg MODEL_ID=...`).

### Combined image: transcriber + Arc Tagger

`Dockerfile.combined` links [arc-tagger-c](https://github.com/WhissleAI/arc-tagger-c) into the same binary: audio in,
transcript plus `arc_tags` (PII, safety, intent, act, affect, roles, events) out, plus `POST /v1/tags`. Build context
is the folder holding both checkouts.

```bash
make -C deploy -j2 ARCTAG=/path/to/arc-tagger-c         # deploy/build/arc-serve-combined
cd .. && docker buildx build -f arc_transcriber/deploy/Dockerfile.combined --target runtime -t arc-transcriber-tagger:0.1.0 .
```

### GPU image (NVIDIA CUDA)

Arc Transcriber (full) is built for GPUs and the Python package runs it on CUDA. `Dockerfile.cuda` serves it with
`python -m arc_transcriber.serve`: the batch routes above (`/v1/audio/transcriptions`, health, `/v1/models`, SageMaker
`/ping` and `/invocations`) with the same request options and response shapes. Not in it: `/v1/realtime`, the Snowflake
and tagger routes; `one_utterance` and `beams` are ignored. One request runs at a time; the rest queue.

```bash
docker buildx build --platform linux/amd64 -f deploy/Dockerfile.cuda --target runtime -t arc-transcriber:cuda .
docker run --gpus all -p 8080:8080 -e HF_TOKEN -v arc-hf:/opt/arc/hf arc-transcriber:cuda   # downloads weights on first start
# weights inside the image (HF_TOKEN is a build secret, not a layer)
docker buildx build --platform linux/amd64 -f deploy/Dockerfile.cuda --target bundled --secret id=hf_token,env=HF_TOKEN -t arc-transcriber:cuda-bundled .
```

- Base `nvidia/cuda:12.8.1-runtime-ubuntu24.04`, torch 2.11.0 (CUDA 12.8 wheels), uid 10001, `HEALTHCHECK` on readiness.
- `ARC_BACKBONE=mini` serves Arc Mini instead. Also `ARC_DEVICE`, `ARC_MODEL` (repo or folder), `ARC_DOMAIN`, `ARC_MODEL_ID`,
  `ARC_LM` / `ARC_LM_WEIGHT` / `ARC_LM_TOPK` (and the `lm_weight` request option).
- Without Docker: `pip install .` then `python -m arc_transcriber.serve --backbone full --device cuda`.
- **Untested on a GPU.** The server's unit tests (`tests/test_serve.py`) and an Arc Mini run on CPU (matches the golden
  transcript and names) pass; the image has not been built or run on an NVIDIA host yet.

## Conformance

```bash
deploy/conformance/run.sh /path/to/arc-v1.1/mini --python /path/to/python-with-arc_audio-deps
deploy/conformance/run.sh /path/to/arc-v1.1/mini --python ... --combined ../arc-tagger-c /path/to/arc-tagger-model
```

It builds and starts the server and checks every route and response format, errors, resampling, SageMaker and
Snowflake shapes, realtime (finals equal the offline transcript), concurrency, and **parity with arc_audio** on the
same audio (text, word times, tags, names, numbers, speakers). With a running Docker daemon it repeats the run against
the image, after checking it starts with `--network none`.

## Folders

| folder | what |
|---|---|
| [`server/`](server/README.md) | the server's C source |
| [`conformance/`](conformance/README.md) | the conformance run |
| [`platforms/`](platforms/README.md) | Hugging Face, SageMaker / AWS Marketplace, Snowflake, NVIDIA NIM |
