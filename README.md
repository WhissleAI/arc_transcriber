# Arc Transcriber

**1step Arc** is a family of streaming speech models. One model gives you the transcript and what it means while the
audio plays: names, numbers, intent, emotion, sounds and more. This repository runs them with **libarc**, a C library with
one header, plus a Python binding, command-line tools and an HTTP / WebSocket server.

It runs on your own machine. English speech, 16 kHz mono. Weights are on
[Hugging Face](https://huggingface.co/WhissleAI/arc-transcriber), for non-commercial use.

## Pick a model

| | **1step Arc Mini** | **1step Arc Full** | **1step Arc Large** |
|---|---|---|---|
| name in this repo | `at2-mini` | `at2-full` | `at2-large` |
| speech model | 44M parameters | 115M | 0.6B |
| download | 0.73 GB, of which 0.58 GB is Hindi | 0.67 GB | 1.6 GB |
| choose it for | laptops and on-device apps | most apps | best transcript, on 8+ cores |
| links names to your list | no | yes | yes |
| Hindi translation line | yes; live from libarc 1.8.3 | no | yes, also live |
| needs ONNX Runtime | only for Hindi | yes | yes |

Accuracy, speed and weak spots for each model are on the
[model page](https://huggingface.co/WhissleAI/arc-transcriber).

## Quick start

You need macOS or Linux, a C compiler, `make` and `curl`.

**1. Get access to the weights.** Accept the licence on the
[model page](https://huggingface.co/WhissleAI/arc-transcriber) (approval is automatic), then log in:

```bash
python3 -m venv .venv && . .venv/bin/activate        # keeps your system Python untouched
pip install -U huggingface_hub && hf auth login      # or skip both lines and export HF_TOKEN=...
```

**2. Get ONNX Runtime.** On macOS, `brew install onnxruntime` and use `ORT=$(brew --prefix onnxruntime)`. On Linux, unpack a
[release](https://github.com/microsoft/onnxruntime/releases) and set `ORT` to its folder, as an absolute path. Mini without Hindi can skip this
step: leave out `ARC_ORT` below, and use `c/build/` in place of `c/build/nft2/`.

**3. Build, download a model, transcribe.**

```bash
git clone https://github.com/WhissleAI/arc_transcriber && cd arc_transcriber
make -C c -j4 ARC_ORT=$ORT
scripts/fetch_model.sh at2-full                                      # checks every file; safe to re-run
c/build/nft2/arc-at2 at2-full examples/example_synth.wav             # a file
c/build/nft2/arc-at2-stream at2-full examples/example_synth.wav      # the same file, as a live stream
```

**Prefer a web page?** `scripts/demo.sh` builds everything and opens a local demo with your microphone. It downloads the older
v2.0 model (1.6 GB), which needs no account. For a current model, run `ARC_MODEL=at2-full scripts/demo.sh`.

## Use it from C

```c
#include <stdio.h>
#include "arc.h"

void print_tags(const float* pcm, size_t n) {              /* 16 kHz mono float, one utterance */
  char err[512];
  arc_at2* m = arc_at2_open("models/at2-full", NULL, err, sizeof err);
  if (!m) { fprintf(stderr, "%s\n", err); return; }

  arc_name_entry names[] = {{.name = "Marcus Delaney", .kind = "person"}};
  arc_at2_set_names(m, names, 1);

  arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);
  if (r && r->n_utts) {
    printf("%s\n", r->utts[0].text);
    for (int i = 0; i < r->utts[0].n_tags; i++)
      printf("  %s: %s\n", r->utts[0].tags[i].tag, r->utts[0].tags[i].text);
  }
  arc_result_free(r);
  arc_at2_destroy(m);
}
```

`arc_at2_open` takes the model's folder; `scripts/fetch_model.sh --dir at2-full` prints it. For live audio, start from
[`c/examples/at2_live.c`](c/examples/at2_live.c), a complete program that reads a microphone.

## Use it from Python

```bash
make -C c shared ARC_ORT=$ORT
pip install -e bindings/python          # needs only NumPy
```

```python
import arc_at2

m = arc_at2.Model("at2-full")
m.set_names(["Marcus Delaney", ("Harbor City Hawks", "team", ["Hawks"])])

u = m.transcribe("examples/example_synth.wav").utterance          # one utterance
print(u.text, [(t.tag, t.text) for t in u.tags])

audio = arc_at2.read_wav("examples/example_synth.wav")            # live audio, or a long file
with m.stream() as s:
    for ev in s.feed(audio[i:i + 1600] for i in range(0, len(audio), 1600)):
        if ev.kind == "final":
            print(ev.text, [(n.heard, n.entity) for n in ev.result.names])
```

**Already have a speech recogniser?** Send its words with `m.tag_words(...)`, or typed text with `m.tag_text(...)`. You get tags
and linked names without running Arc's own recogniser.

## Add-on heads

Extra read-outs for 1step Mini that you take one at a time: voice style (whisper, singing, laughing), everyday sounds
(siren, cough, typing and others), stuttering, and the private details on a form. All are test versions. See [docs/HEADS.md](docs/HEADS.md).

## Know the limits

- **Not a redaction or moderation tool.** Private details and safety labels miss too much on real speech. Keep a person in
  the loop.
- **Not an alarm detector.** Several sound events are off by default because they fire too often.
- **Word times are approximate**, and late by about half a second in the published packages of Full and Large. Do not mute or cut
  audio by them: see [How exact are word times?](docs/v2/README.md#how-exact-are-word-times)
- **Check names and numbers** before acting on them. A names list helps.
- **One live stream per loaded model.** Open one model per stream and plan memory for each: about 0.4 GB for Full.

## Documentation

| I want to | read |
|---|---|
| build an app: files, live audio, names, Hindi, typed text | [Developer guide](docs/v2/README.md) |
| look up a call | [C API](docs/v2/api-c.md) · [Python API](docs/v2/api-python.md) · [`arc.h`](c/include/arc.h) |
| see every tag and what its score means | [Tag catalogue](docs/v2/tags.md) |
| run a server | [Server guide](deploy/README.md) |
| skip the build | [Prebuilt binaries](docs/v2/prebuilt.md) |
| see what changed | [Changelog](CHANGELOG.md) |
| use a cloud API, or tag text on its own | [Whissle SDKs](https://whissle.ai/sdks) · [Arc Tagger](https://github.com/WhissleAI/arc-tagger-c) |
| keep using Arc v1 or Arc Transcriber Space | [Previous generation](docs/V1.md) |

All pages: [docs/](docs/README.md). Questions and bugs: [Issues](https://github.com/WhissleAI/arc_transcriber/issues).

## Licence

Code and Arc weights are **CC BY-NC 4.0 plus the Whissle terms** in [LICENSE](LICENSE): non-commercial use only. Some model
parts come from third parties under their own licences: see [NOTICE](NOTICE), [MODEL_NOTICE.md](MODEL_NOTICE.md) and the
`NOTICE` or `MANIFEST.json` in each model folder.

**Commercial use** (in a product or service, paid or hosted services, business use, or commercial use of outputs) needs a
separate written licence from Whissle Inc.: ksingla@whissle.ai.

Whissle Inc. owns Arc and keeps all rights not expressly granted; the public licences do not limit its own use of Arc or its
right to license Arc on other terms. No patent or trademark rights are granted; "Whissle", "Whissle Arc", "Arc Mini" and
"Arc Transcriber" are Whissle Inc. trademarks. Contributions: [CONTRIBUTING.md](CONTRIBUTING.md), which includes a licence
grant that lets Whissle Inc. relicense them.
