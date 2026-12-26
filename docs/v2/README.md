# Developer guide: 1step Arc Mini, Full and Large

1step Arc models give live English transcripts. Each transcript comes with inline tags (entities,
numbers, contacts, toxicity, claims), utterance heads (intent, dialogue act, emotion, topic, voice and style), sound
events, names linked to your own list, and an optional Hindi line. They run natively through **libarc** (C11) and
ONNX Runtime. Docker is optional (see [docker.md](docker.md)).

| page | |
|---|---|
| this page | install, then [pick your use case](#pick-your-use-case) |
| [tags.md](tags.md) | the tag catalogue: every head, its labels, an example, what the confidences mean |
| [api-c.md](api-c.md) | C API reference: `arc_at2_*`, the load config, errors, versions, thread safety |
| [api-python.md](api-python.md) | Python binding reference (`import arc_at2`) |
| [prebuilt.md](prebuilt.md) | prebuilt binaries for macOS (Apple silicon), and how to build one for Linux |
| [docker.md](docker.md) | Optional: Docker |

## Models

Three models share this layout and this API (`arc_at2_open` / `arc_at2_transcribe` / `arc_at2_stream_*`, Python
`arc_at2.Model`). They are published in the gated Hugging Face repo
[WhissleAI/arc-transcriber](https://huggingface.co/WhissleAI/arc-transcriber) (accept the terms once, then `hf auth login`
or `HF_TOKEN`); `scripts/fetch_model.sh NAME` downloads and checks one into `~/.cache/arc/NAME`. With
`ARC_AUTO_FETCH=1`, the command-line tools and the server fetch a missing model on first use.

| registry name | model | folder on Hugging Face | size | ASR runs on | extras |
|---|---|---|---|---|---|
| `at2-large` | 1step Arc Large (v2.1, int8) | `large/` | 1.6 GB | ONNX Runtime | names linker, Hindi line, calibrated scores |
| `at2-full` | 1step Arc Full | `full/` | 0.67 GB | ONNX Runtime | names linker; calibrated scores from model version 2.1.0 (needs libarc 1.8.0) |
| `at2-mini` | 1step Arc Mini | `mini/` | 0.73 GB, of which 0.58 GB is `hindi/` (optional: you can delete that folder) | libarc's own C (no ONNX Runtime) | Hindi line (ONNX Runtime) |

**1step Arc Mini differs in three ways.** Its speech model runs in libarc itself, so a build without ONNX Runtime can transcribe,
stream and tag. Its streams cut utterances at pauses and send `partial` updates about every second, so the lookahead setting
does not apply. Published packages have no names linker for it: `set_names` returns a state error.

**Lookahead** sets how much audio the recogniser waits for before each step. A shorter one answers sooner, costs more compute and
makes more mistakes.

| setting | chunks | in |
|---|---|---|
| `70,1` | 160 ms | Full, Large |
| `70,6` | 560 ms | Full, Large; the default for streams |
| `70,13` | 1.12 s | Full; its default for whole files |

`at2-v2-int8` is the older v2.0 model. It needs no account to download, and `scripts/demo.sh` uses it by default.

## Install (native)

You need a model bundle, which is a folder with `asr/`, `tags/` and (optionally) `hindi/`, for example
`at2-full`. Below it is called `MODEL`: a folder, or in Python and the command-line tools also a registry name.

**Option A: prebuilt.** Unpack `arc-transcriber-v2-<version>-<platform>.tar.gz` (see [prebuilt.md](prebuilt.md)).
ONNX Runtime is inside, and nothing else is needed. The download is for macOS on Apple silicon:

```bash
bin/arc-at2 MODEL clip.wav                    # transcript, tags
PYTHONPATH=python python -c "import arc_at2; print(arc_at2.Model('MODEL').tag_text('call Jabari Smith').utterance.tags)"
```

**Option B: from source.** Use a C compiler, `make`, and ONNX Runtime: `brew install onnxruntime` on macOS
(then `ARC_ORT=$(brew --prefix onnxruntime)`), or an unpacked [release](https://github.com/microsoft/onnxruntime/releases)
such as `onnxruntime-linux-x64-1.23.2`. You can leave it out for 1step Arc Mini without Hindi, or if you only tag typed text.

```bash
make -C c ARC_ORT=/path/to/onnxruntime                 # c/build/nft2/: libarc.a, arc-at2, arc-at2-stream, tests
make -C c shared ARC_ORT=/path/to/onnxruntime          # c/build/nft2/libarc.dylib (.so on Linux), for bindings
make -C c test ARC_ORT=/path/to/onnxruntime AT2=MODEL  # unit tests + load-config checks on the bundle
pip install -e bindings/python                         # import arc_at2 (numpy only), finds c/build/nft2/libarc.*
```

Without `ARC_ORT`, everything builds into `c/build/` with no dependency beyond libc. That build runs 1step Arc Mini on audio
(transcript, tags, streams; no Hindi). With Full and Large it tags text and another recogniser's words, but has no audio.

## Pick your use case

Every recipe loads only what it needs: `components` chooses the parts and `heads` chooses the tag heads. A head you
leave out is not computed. The Python and C forms are the same call (`Model(...)` is `arc_at2_open` with an
`arc_at2_config`).

### 1. ASR only (words and times)

The recogniser and nothing else. There is no tag layer, so it uses the least memory and CPU.

```python
m = arc_at2.Model(MODEL, components=["asr"])
r = m.transcribe("clip.wav")                  # one utterance; use stream() for long audio
for w in r.utterance.words: print(w.text, w.start, w.end)
```

```c
arc_at2_config c; arc_at2_config_default(&c);
c.components = ARC_AT2_ASR;
arc_at2* m = arc_at2_open(MODEL, &c, err, sizeof err);
arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);       /* r->utts[0].words, .text; no tags, no heads */
```

#### How exact are word times?

A streaming recogniser writes a word some time after it is said, so the raw word times of 1step Arc Full and Large are late. From
libarc 1.8.3 on, times are corrected when the model package says how late its recogniser writes (a `word_times` section in its
`calibration.json`). Ask with `m.word_times_corrected` (Python) or `arc_at2_word_times(m)` (C). **The packages of 1step Arc Full
2.1.0 and Large published up to December 2026 have no such section: their word times stay late**, also with 1.8.3. 1step Arc Mini
places its words on the sound itself and needs no correction.

The delay depends on the lookahead, so the values are kept per lookahead, and one that was not measured is left uncorrected:
`{"word_times": {"lookahead": {"70,1": {"start_late_s": …}, …}}}`. After `set_lookahead` or opening a stream with another
lookahead, `word_times_corrected` answers for the new one.

Share of words whose reported start or end is within 0.2 s of the true one, one-shot, on clips not used to set the correction:

| | Start, meetings | Start, phone calls | Start, read speech | End, meetings | End, phone calls | End, read speech |
|---|---|---|---|---|---|---|
| Mini | 91 % | 95 % | 93 % | 86 % | 87 % | 88 % |
| Full, as published | 2 % | 0 % | 2 % | 22 % | 11 % | 19 % |
| Full, corrected | 93 % | 94 % | 96 % | 86 % | 94 % | 97 % |
| Full 70,6, corrected | 93 % | 94 % | 96 % | 86 % | 94 % | 95 % |
| Full 70,1, corrected | 93 % | 90 % | 97 % | 86 % | 91 % | 95 % |
| Large, as published | 1 % | 3 % | 2 % | 18 % | 19 % | 25 % |
| Large, corrected | 77 % | 69 % | 74 % | 75 % | 70 % | 75 % |
| Large 70,6, corrected | 80 % | 69 % | 74 % | 80 % | 70 % | 74 % |

Rows without a lookahead are for the package's default. Uncorrected starts are late by about 0.45 s (Full) and 0.5 s (Large; 0.4 s
with 70,6). Only words that the recogniser got right are counted (351 to 717 per
cell). True times: hand-made for the meetings; for phone calls and read speech from a separate alignment program, which was checked
against the hand-made ones. Times in a stream are the same as one-shot, apart from a few clips where the words themselves differ.

**Muting or cutting out words.** Do not use a word's own start and end: they leave part of many words audible. Without
the correction, the times of Full and Large must not be used for this at all. `word_cover` gives a wider stretch that also
takes in the pauses around the word:

```python
ws = [w for u in r.utterances for w in u.words]           # all words, in order
a, b = m.word_cover(ws, 3, 5, audio_s=seconds)            # hides words 3 to 5; UnsupportedError: no measured margins
```

On the same clips it held 97.5 to 99.8 % of the words whole, but only 84 to 92 % of words longer than 0.6 s, and it hides 0.8 to 1.1 s
of other sound per word. It is no guarantee: words that were misheard or missed are not found at all. For private details, have a
person check the result.

### 2. ASR and tags

You get words plus spans (`ent`, `num`, `pii`, `tox`, `claim_w`) and utterance heads. To keep it cheap, ask for the
heads you use:

```python
m = arc_at2.Model(MODEL, components=["asr", "tags"], heads=["ent", "num", "intent2", "act", "emo"])
u = m.transcribe("clip.wav").utterance
print(u.text, [(t.tag, t.text) for t in u.tags], u.intent, u.act, u.heads["emo"].top(2))
```

```c
const char* heads[] = {"ent", "num", "intent2", "act", "emo"};
c.components = ARC_AT2_ASR | ARC_AT2_TAGS; c.heads = heads; c.n_heads = 5;
```

### 3. Add names (link to your list)

Add the linker and give it a list. Each entity span of a name type gets a record: `linked` to an entry,
`not_in_list`, or `abstain`.

```python
m = arc_at2.Model(MODEL, components=["asr", "tags", "linker"])
m.set_names(["Marcus Delaney", ("Theo Brandt", "person"), {"name": "Harbor City Hawks", "kind": "team", "aliases": ["Hawks"]}])
r = m.transcribe("examples/example_synth.wav")
for n in r.names: print(n.heard, n.state, n.entity, round(n.p, 2))
```

```c
arc_name_entry kb[] = {{.name = "Marcus Delaney", .kind = "person"}, {.name = "Theo Brandt", .kind = "person"}};
c.components = ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_LINKER;
arc_at2* m = arc_at2_open(MODEL, &c, err, sizeof err);
arc_at2_set_names(m, kb, 2);                 /* encoded once; keep it while the list is unchanged */
```

The list is encoded once, so changing it costs one `set_names`. Lists of 10,000 entries work (encoding takes about
0.6 s, once).

### 4. Add Hindi

Add `"hindi"` (or `hindi=True`) to get a Hindi line per final utterance. It reads the tag trunk, so it needs
`tags`. Numbers are kept digit for digit by default (`hindi_numbers`, see below). `hindi_beam=1` is greedy and faster.

```python
m = arc_at2.Model(MODEL, components=["asr", "tags", "hindi"], hindi_beam=1)
print(m.transcribe("clip.wav").utterance.hindi)
```

```c
c.components = ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_HINDI; c.hindi_beam = 1;
/* ... */ const char* hi = arc_utt_hindi(r, 0);
```

Typed text works the same way. Every `tag_text` or `tag_words` call on a model opened with Hindi returns the Hindi line
(not while a stream is open on that model):

```python
m = arc_at2.Model(MODEL, components=["tags", "hindi"])
print(m.tag_text("I will call you at five").utterance.hindi)
```

**Numbers.** From libarc 1.8.4 every number of the English, written or spoken, is put into the Hindi digit for digit, and the
numbers of both lines are compared at the end. If they do not agree, there is no Hindi for that sentence, and `hindi_why` (C:
`arc_utt_hindi_why`) is `"numbers_differ"`, or `"too_many_numbers"` for more than four numbers in a stretch that cannot be cut. Show
the English then:

```python
u = m.tag_text("My number is 555-015-2601.").utterance
show(u.hindi if u.hindi else u.text)     # u.hindi_why says why there is none
```

Digits that were said one by one come back as digits, with a comma where the speaker paused: "five five five, oh one five" is
"555, 015". A number said in groups keeps them: "forty two seventeen eighty eight oh three" is "42 17 88 03". The order of separate numbers is not checked: Hindi often turns "3 boxes for 40 dollars" round.

#### Live Hindi

`hindi="live"` gives Hindi that grows while someone is speaking (1step Arc Large; 1step Arc Mini from libarc 1.8.3):

```python
m = arc_at2.Model(MODEL, components=["asr", "tags", "hindi"])
with m.stream(hindi="live") as s:
    for ev in s.feed(chunks):
        if ev.kind == "live":     # the open utterance: ev.hindi may still change, ev.hindi_stable will not
            show(ev.id, ev.hindi_stable, ev.hindi)
        elif ev.kind == "final":  # replaces the live line with the same ev.id
            show(ev.id, ev.hindi, ev.hindi)
```

In C, set `.hindi = ARC_AT2_HINDI_LIVE` and read `hindi` and `hindi_stable` of the `ARC_AT2_OUT_LIVE` records.

- `hindi_stable` is the beginning on which two translations in a row agreed. It never changes until the final. The final line is a
  new, better translation, and may word that part differently.
- A number that is still being said, or was only partly translated, is never in `hindi_stable`.
- The final line is the same as with `hindi="final"`.
- 1step Arc Mini translates only when the words have changed, and at most once a second within an utterance. The words come first: each `live` record
  follows the `partial` record with the same words.
- A live translation runs inside `push`, so the next `push` waits for it. On an Apple M3 Pro with 2 threads and 1step Arc Mini 2.1.0
  it took 96 ms (median) and 302 ms (95th percentile). Per second of speech, live Hindi took 0.63 s of processor time in all,
  against 0.41 s with Hindi on finals only.

### 5. Typed text, without ONNX Runtime

The tag layer and the linker are libarc's own C. Typed text, or another recogniser's words, need no ONNX Runtime and
no `asr/`. A libarc built without `ARC_ORT` is enough.

```python
m = arc_at2.Model(MODEL)                        # default: tags + linker
r = m.tag_text("call Jabari Smith at five")
r = m.tag_words([("call", 0.0, 0.3), ("Jabari", 0.3, 0.7), ("Smith", 0.7, 1.0)])   # another ASR's words + times
```

```c
arc_result* t = arc_at2_tag_text(m, "call Jabari Smith at five", NULL);
```

The C parts can also be loaded from memory, for apps that embed the weights. Pass `blobs`
(`{"tags/tags.json": bytes, "tags/tags.safetensors": ..., "tags/tokenizer.model": ..., "tags/linker.safetensors": ...}`)
and no folder. In C, the buffers are used in place and must outlive the handle. Typed text is out of distribution
for a model trained on transcripts, so check [what the confidences mean](tags.md#what-a-confidence-means) before you
threshold.

### 6. Streaming (live)

This is one continuous audio input in chunks of any size. You get `partial` records (words so far), `tags` records
(provisional tags with per-word stability), optional `live` records, and a `final` record per utterance (the full
result). Utterances close after `endpoint_ms` (640 ms) without a new word.

```python
m = arc_at2.Model(MODEL, components=["asr", "tags", "linker"])
m.set_names(["Marcus Delaney", "Theo Brandt"])
x = arc_at2.read_wav("examples/example_synth.wav")
with m.stream(lookahead="70,1") as s:          # 160 ms chunks (70,6: 560 ms, cheaper)
    for ev in s.feed(x[i:i + 1600] for i in range(0, len(x), 1600)):   # feed = push each chunk, then finish
        if ev.kind == "final":
            print(ev.text, [(n.heard, n.state) for n in ev.result.names])
```

```c
arc_at2_stream_config sc = {.lookahead = "70,1", .on_output = on_out, .user = app};
arc_at2_stream* s = arc_at2_stream_open(m, &sc);
arc_at2_stream_push(s, pcm, n);      /* as audio arrives; on_out runs inside, on this thread */
arc_at2_stream_finish(s);            /* end of audio: the last FINAL */
arc_at2_stream_close(s);
```

Each `arc_at2` has one stream. For several live sessions, open one model per session or per thread, and plan memory for
each. The tag layer and linker are memory-mapped and shared; ONNX Runtime loads its own copy of the speech model (Full, Large) and
of Hindi every time, about 0.4 GB per open model for Full. See [thread safety](api-c.md#thread-safety).

### Command line

```bash
c/build/nft2/arc-at2 MODEL clip.wav [--hindi] [--lookahead 70,6]                   # one-shot
c/build/nft2/arc-at2-stream MODEL clip.wav --names examples/example_names.json     # streamed from a file
deploy/build/arc-serve --model MODEL --port 8080                                    # HTTP + WebSocket (deploy/README.md)
```

## Versions

A bundle's `MANIFEST.json` may carry `model_version` and `min_libarc`. libarc checks `min_libarc` when it loads the
bundle. If the library is older, the load fails with a message such as "model ... needs libarc >= X, but this libarc
is Y" (`ARC_E_VERSION`, or `arc_at2.VersionError` in Python). Bundles without these fields load as before.
`Model.info` / `arc_at2_model_info` report what was loaded.
