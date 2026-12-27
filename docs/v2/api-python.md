# Python API for 1step Arc models (`import arc_at2`)

The binding lives in `bindings/python`. It is a thin ctypes layer over libarc's `arc_at2_*` API ([api-c.md](api-c.md))
and needs NumPy only. Install it with `pip install -e bindings/python` after `make -C c shared [ARC_ORT=...]`.

## Finding libarc

The binding looks in this order:

1. `ARC_LIB` (a path to `libarc.dylib` / `libarc.so`)
2. `arc_at2/lib/`
3. a prebuilt release's `lib/`, when run from its `python/` folder
4. the checkout's `c/build/nft2/`, then `c/build/`
5. `$ARC_HOME/lib`

It refuses a library with another ABI, or one older than 1.7.0 (a model may need a newer one: `min_libarc` in its `MANIFEST.json`, checked when it is opened). `arc_at2.libarc_version()` and `arc_at2.backend()`
(`"onnxruntime 1.23.2"`, or `"none"` for text only) tell you which library was loaded, and `Model.info.library` gives
its path.

## Model

```python
arc_at2.Model(model, *, components=None, heads=None, hindi=False, threads=4, lookahead=None,
              precision="auto", load="mmap", hindi_beam=0, hindi_numbers=None, blobs=None)
```

| argument | |
|---|---|
| `model` | a folder, or a registry name (`at2-full`) resolved to `${ARC_MODEL_HOME:-~/.cache/arc}/NAME`, the folder `scripts/fetch_model.sh` fills. `None` with `blobs`. |
| `components` | any of `"asr"`, `"tags"`, `"linker"`, `"hindi"`. `None` = tags + linker, with the ASR on the first audio call when it can load. |
| `heads` | tag head names to compute and report (`None` = all; `Model.catalog()` lists them) |
| `hindi` | `True` adds `"hindi"` (with `components=None`: tags, linker, Hindi, and the ASR when available) |
| `precision` | `"auto"`, `"int8"` or `"fp32"`, for components that ship both ([api-c.md](api-c.md#load-config-arc_at2_config)) |
| `load` | `"mmap"` or `"read"` (libarc's weight files read into memory at load) |
| `lookahead` | `"70,1"`, `"70,6"`, `"70,13"` (1step Arc Full only) or `None` |
| `hindi_beam`, `hindi_numbers` | Hindi beam (0 = 4, 1 = greedy); number placeholders (`None` = default on) |
| `blobs` | `{"tags/tags.json": bytes, ...}`: the C parts from memory (the binding keeps the bytes alive) |

| method / property | returns | |
|---|---|---|
| `transcribe(audio, *, names=True, events=True)` | `Result` | one utterance. `audio` is a WAV path, a float32 or int16 array, or (n, channels); 16 kHz. |
| `tag_text(text, *, names=True)` | `Result` | typed text (no times) |
| `tag_words(words, *, names=True)` | `Result` | another recogniser's words: strings, or `(text, start, end)` |
| `word_times_corrected` (property) | | True when the package states its recogniser's delay, so that word times are corrected (1.8.3) |
| `word_cover(words, first, last=None, *, audio_s=0.0)` | | `(from, to)` in seconds: the sound to mute so that words first to last are very likely hidden whole. `words`: all words of the recording, in order. No guarantee; `UnsupportedError` without measured margins (1.8.3) |
| `clip_end` (property) | | what the tags hear at the end of a clip: `"none"`, or `"silence_0.5s"` for 1step Arc Full and Large with a library before 1.8.5. A calibration fits only scores read the same way (1.8.5) |
| `set_names(names)` | | entries: `"Name"`, `(name, kind[, aliases])`, or `{"name", "kind", "group", "aliases"}`. `[]` clears the list. |
| `set_names_search(on=True)` | | look for the list in all words, not only in tagged names; overrides what the package says (1.8.4) |
| `set_listen(start=2.0, cont=3.0)` | | experimental, medicine lists, 1step Arc Mini: a second reading with the list in mind; `0, 0` = off (1.8.4) |
| `set_lookahead(la)` | | |
| `stream(**options)` | `Stream` | see below |
| `info` | `ModelInfo` | dir, name, model_version, min_libarc, libarc_version, components, lookahead, hindi_int8, load, threads, n_heads, n_heads_on, backend, library |
| `catalog()` | `[HeadInfo]` | every head: name, kind, labels, enabled, computed |
| `close()` / `with Model(...) as m:` | | frees the model (also on garbage collection) |

`arc_at2.read_wav(path)` reads PCM 16/24/32-bit or float WAV into 16 kHz mono float32. It refuses other rates rather
than resampling silently.

## Stream

```python
with m.stream(lookahead="70,6", endpoint_ms=0, max_utt_s=0, hindi="off", hindi_beam=0, live_every_s=0,
              live_tags=False, tags_every_ms=0, names=True, events=True, on_event=None) as s:
    events = s.push(chunk)          # list of StreamEvent produced by this push (on_event is also called)
    events = s.end_turn()           # close the open utterance now
    events = s.finish()             # end of audio
    for ev in s.feed(chunks): ...   # push each chunk, yield events, then finish
    compute_s, audio_s = s.stats()
```

`0` means the C default (`endpoint_ms` 640, `max_utt_s` 25, `live_every_s` 1.0, `tags_every_ms` auto). `hindi` is
`"off"`, `"final"` or `"live"`, and needs a model loaded with Hindi. One stream per model: a second `stream()`, or
`transcribe` while it is open, raises `StateError`. See [live Hindi](README.md#live-hindi) for `hindi="live"`. An exception raised in `on_event` is re-raised by the call that
triggered it.

## Results (dataclasses, all with `to_dict()`)

| class | fields |
|---|---|
| `Result` | `utterances`, `names`, `events`, `audio_s`, `wall_ms`; `.utterance` (the first), `.text` |
| `Utterance` | `text`, `start`, `end`, `words`, `tags`, `intent` (`Label` or None), `act`, `heads` (`{name: Head}`), `hindi`, `hindi_why` (why there is no Hindi although it is on: `"numbers_differ"`, `"too_many_numbers"`) |
| `Word` | `text`, `start`, `end` (None for typed text), `tag`, `tag_begin` |
| `Span` | `tag`, `word_begin`, `word_end`, `text` |
| `Head` | `name`, `kind`, `labels`, `p` (numpy, shape (rows, labels)), `label`, `label_p`; `.top(k, row=0)` |
| `Name` | `heard`, `tag`, `state` (`linked`, `not_in_list` or `abstain`), `entity`, `kb_index`, `p`, `start`, `end`, `via` |
| `Event` | `label`, `start`, `end`, `p` |
| `StreamEvent` | `kind` (`partial`, `tags`, `live` or `final`), `id`, `text`, `start`, `end`, `words`, `result`, `hindi`, `hindi_stable`, `stable`, `audio_s`, `ms` |

`to_dict()` turns NumPy arrays into lists, so `json.dumps(r.to_dict())` works.

## Errors

Every libarc failure raises an `ArcError` subclass. `.code` is the `ARC_E_*` value and `str()` is libarc's message.

| exception | code |
|---|---|
| `ArgumentError` (also a `ValueError`) | `ARC_E_ARG` |
| `ModelError` | `ARC_E_MODEL` (and an unresolvable registry name) |
| `VersionError` | `ARC_E_VERSION` |
| `UnsupportedError` | `ARC_E_UNSUPPORTED`, such as Full or Large audio with a libarc built without ONNX Runtime |
| `StateError` | `ARC_E_STATE` |
| `MemoryError` | `ARC_E_NOMEM` |
| `ArcError` | anything else |

## Threads

The C rules apply ([thread safety](api-c.md#thread-safety)). Use one `Model` per thread, or a lock. ctypes releases
the GIL during libarc calls, so separate models on separate threads run in parallel.

## Tests

```bash
ARC_AT2_MODEL=/path/to/at2-full python -m pytest bindings/python/tests
```

The audio tests skip when libarc has no ONNX Runtime. Point `ARC_LIB` at a text-only build to run the no-ONNX-Runtime
checks.
