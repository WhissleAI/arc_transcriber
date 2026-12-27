# C API for 1step Arc models (`arc_at2_*`)

The header is `c/include/arc.h` (the section "Arc Transcriber v2"). Link `libarc.a`, or `libarc.dylib` / `libarc.so`
built with `make -C c shared`. 1step Arc Full and Large need a libarc built with ONNX Runtime (`make ARC_ORT=...`)
for audio, and so does Hindi. 1step Arc Mini's audio and typed-text tagging need only libc. This page covers libarc 1.8.5 (`ARC_VERSION`, ABI 2).

## Lifecycle

```c
#include "arc.h"
char err[1024];
arc_at2_config c;
arc_at2_config_default(&c);                 /* always start from the defaults */
c.components = ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_LINKER;
arc_at2* m = arc_at2_open("models/at2-full", &c, err, sizeof err);
if (!m) { fprintf(stderr, "%s (code %d)\n", err, arc_last_error_code()); return 1; }
/* ... arc_at2_transcribe / arc_at2_tag_text / arc_at2_stream_* ... */
arc_at2_destroy(m);
```

| call | |
|---|---|
| `void arc_at2_config_default(arc_at2_config* c)` | fills the defaults (below) |
| `arc_at2* arc_at2_open(const char* dir, const arc_at2_config* c, char* err, size_t err_len)` | loads a v2 folder; `c` NULL = defaults; NULL on failure (message in `err` and `arc_last_error()`, category in `arc_last_error_code()`) |
| `arc_at2* arc_at2_create(const char* dir, int threads, char* err, size_t err_len)` | `arc_at2_open` with the defaults and `threads` (kept for existing code) |
| `void arc_at2_destroy(arc_at2* m)` | frees everything (NULL is fine) |
| `int arc_model_kind(const char* dir)` | `ARC_MODEL_AT2` for a v2 folder (tags/ or an ASR-only asr/), else `ARC_MODEL_V1` / `_NFT2` / `_UNKNOWN` |

## Load config: `arc_at2_config`

| field | default | |
|---|---|---|
| `components` | `ARC_AT2_COMPONENTS_DEFAULT` (0) | bits `ARC_AT2_ASR`, `ARC_AT2_TAGS`, `ARC_AT2_LINKER`, `ARC_AT2_HINDI`. 0 = tags + linker, with the ASR opened on the first audio call when `asr/` exists and libarc has ONNX Runtime (the old `arc_at2_create` behaviour). A component you name is loaded now, and a failure fails the open. `LINKER` and `HINDI` need `TAGS`. |
| `heads`, `n_heads` | NULL, 0 (all) | tag heads to compute and report, by name ([tags.md](tags.md)). Others are not computed: their projection is skipped. `ent` is computed for the linker and `num` for Hindi number placeholders, but these are reported only if listed. An unknown name gives `ARC_E_ARG`, and the message lists the model's heads. |
| `precision` | `ARC_AT2_PRECISION_AUTO` | `_INT8` / `_FP32`: which file to load where a component ships both. In today's bundles that is the Hindi step graph (`hindi_step.onnx` / `hindi_step.int8.onnx`). AUTO = float when present. When only one file exists, it is used. |
| `threads` | 4 | libarc's pool and ONNX Runtime intra-op threads (0 = 4) |
| `lookahead` | NULL | `"70,1"` (160 ms ASR chunks), `"70,6"` (560 ms) or, in 1step Arc Full, `"70,13"` (1.12 s). 1step Arc Mini ignores it. NULL = `asr/config.json`'s default. Streams use `"70,6"` unless this or the stream config names one. |
| `hindi_beam` | 0 (= 4) | Hindi beam width; 1 = greedy |
| `hindi_num_placeholders` | -1 (on) | numbers kept digit for digit through Hindi (0 off, 1 on) |
| `load` | `ARC_AT2_LOAD_MMAP` | `_READ` reads libarc's weight files (`tags/`, the linker) into memory at open instead of mapping them. ONNX Runtime loads the ASR and Hindi graphs its own way in both modes. |
| `blobs`, `n_blobs` | NULL, 0 | files served from memory: `{path relative to the folder, data, size}`, for example `"tags/tags.safetensors"`. Weights are used in place, so the buffers must stay valid until `arc_at2_destroy`. `dir` may be NULL when every file needed is a blob. ASR and Hindi cannot come from blobs (`ARC_E_UNSUPPORTED`). |

Always initialise the struct with `arc_at2_config_default`. Fields may be added at the end in later versions.

## Introspection

| call | |
|---|---|
| `int arc_at2_model_info(const arc_at2* m, arc_at2_info* out)` | the folder, `MANIFEST.json` `name` / `model_version` (`"unknown"` when absent) / `min_libarc`, `ARC_VERSION`, the loaded components, `asr_on_first_use`, lookahead, `hindi_int8` (-1 when there is no Hindi), load mode, threads, heads (total / reported), and the ONNX Runtime backend (`"none"` without it) |
| `int arc_at2_n_heads(const arc_at2* m)` | the model's tag heads (0 without the tag layer) |
| `int arc_at2_head_desc(const arc_at2* m, int i, arc_at2_head_info* out)` | head i: `name`, `kind`, `n`, `labels`, `enabled` (reported), `computed` |
| `const char* arc_version(void)`, `int arc_abi_version(void)` | `"1.8.5"`, 2 |
| `int arc_version_compare(const char* a, const char* b)` | -1 / 0 / 1 for `"MAJOR.MINOR.PATCH"` |

## Calls

| call | needs | |
|---|---|---|
| `int arc_at2_word_times(const arc_at2* m)` | | 1: word times are corrected for the recogniser's delay (`word_times` in `calibration.json`); 0: as the recogniser wrote them, late for 1step Arc Full and Large (1.8.3) |
| `int arc_at2_word_cover(const arc_at2* m, const arc_ext_word* words, int n, int first, int last, float audio_s, float* from, float* to)` | | the sound to mute so that words first to last are very likely hidden whole; -1 without measured margins (1.8.3) |
| `const char* arc_at2_clip_end(const arc_at2* m)` | | what the tags hear at the end of a clip: `"none"` = nothing added. 1step Arc Full and Large were read with half a second of silence up to 1.8.4, so their scores differ from older versions (1.8.5) |
| `int arc_at2_set_names(arc_at2* m, const arc_name_entry* names, int n)` | linker | the names list (`name`, `kind`, `group`, `aliases`), encoded once; n = 0 clears it. On failure the old list stays. |
| `int arc_at2_set_names_search(arc_at2* m, int on)` | linker | look for the list in all words, not only in tagged names; overrides what the package says (1.8.4) |
| `int arc_at2_set_listen(arc_at2* m, float start, float cont)` | asr | experimental, medicine lists, 1step Arc Mini: a second reading with the list in mind; 0, 0 = off (1.8.4) |
| `arc_result* arc_at2_transcribe(arc_at2* m, const float* pcm, size_t n, const arc_options* opt)` | ASR | one utterance of 16 kHz mono float. Words with times, and with `tags`: spans, heads, names, events, Hindi. `opt`: `names` (default 1 when a list is set) and `events` (default 1); NULL = defaults. Long audio: use a stream. |
| `arc_result* arc_at2_tag_text(arc_at2* m, const char* text, const arc_options* opt)` | tags | typed text, split on spaces (no times, no frame heads) |
| `arc_result* arc_at2_tag_words(arc_at2* m, const float* H, int T, const arc_ext_word* w, int n, const arc_options* opt)` | tags | another recogniser's words (times in seconds, or -1), optionally with v2 encoder frames `H [T, 1024]` |
| `void arc_result_free(arc_result* r)` | | |
| `int arc_utt_heads(const arc_result* r, int i, const arc_head** heads)` | | the reported heads of utterance i: `head`, `kind`, `n`, `labels`, `rows`, `p [rows, n]`, `label` / `label_p` (cls) |
| `const char* arc_utt_hindi(const arc_result* r, int i)` | | the Hindi line, or NULL |
| `const char* arc_utt_hindi_why(const arc_result* r, int i)` | | why there is no Hindi although it is on: `"numbers_differ"` or `"too_many_numbers"`; else NULL. From 1.8.4. |
| `int arc_at2_set_hindi(arc_at2* m, int on, const arc_at2_hindi_config* c, char* err, size_t err_len)` | tags | loads (or unloads) Hindi after open. `c` NULL = the open config's precision and beam. |
| `int arc_at2_set_lookahead(arc_at2* m, const char* la)` | | reopens the ASR at the next audio call |
| `void arc_at2_keep_trunk(arc_at2* m, int on)` / `int arc_utt_trunk(...)` | tags | the tag trunk's output rows in each result (Hindi research, probes) |

Where results go: `arc_utt.text`, `.words` (`arc_word.tag` = the first span over the word), and `.tags`, the spans of
`ent`, `num`, `pii`, `tox` and `claim_w` (as `"claim"`). `arc_utt.intent` comes from `intent2` and `arc_utt.act` from
`act`. Then come `arc_result.events` (the `events` head, audio only) and `arc_result.names` (`heard`, `tag`, `state`
`linked` / `not_in_list` / `abstain`, `entity`, `kb_index`, `p`, `via`). The fields of `arc_utt` and `arc_name` that
are not listed here belong to v1 / NFT2 and are left empty by v2. The heads and labels are in [tags.md](tags.md).

## Streams

```c
static void on_out(const arc_at2_stream_out* o, void* user) {
  if (o->kind == ARC_AT2_OUT_FINAL) printf("%d: %s\n", o->id, o->text);   /* o->r: the utterance's arc_result */
}
arc_at2_stream_config sc = {.lookahead = "70,6", .on_output = on_out, .user = NULL};
arc_at2_stream* s = arc_at2_stream_open(m, &sc);
while (more_audio) arc_at2_stream_push(s, pcm, n);
arc_at2_stream_finish(s);
arc_at2_stream_close(s);
```

| call | |
|---|---|
| `arc_at2_stream* arc_at2_stream_open(arc_at2* m, const arc_at2_stream_config* c)` | needs the ASR. `ARC_E_STATE` if a stream is already open on `m`, or if `hindi` is requested without Hindi loaded. |
| `int arc_at2_stream_push(s, pcm, n)` | 16 kHz mono float, any length. Records come from inside the call. |
| `int arc_at2_stream_end_turn(s)` | closes the open utterance now (its FINAL) |
| `int arc_at2_stream_finish(s)` | end of audio: the tail and the last FINAL. A second finish, or a push after it, is `ARC_E_STATE`. |
| `void arc_at2_stream_close(s)` | frees the stream; the model can open another |
| `void arc_at2_stream_stats(s, &compute_s, &audio_s)` | wall time inside the calls, and audio pushed |

Config: `lookahead`, `endpoint_ms` (640), `max_utt_s` (25), `hindi` (`ARC_AT2_HINDI_OFF` / `_FINAL` / `_LIVE`),
`hindi_beam`, `live_every_s` (1.0), `live_tags`, `tags_every_ms` (0 = auto, < 0 = off), `no_names`, `no_events`,
`on_output`, `user`. Records: `ARC_AT2_OUT_PARTIAL` (words so far), `_TAGS` (provisional tags with per-word
`stable`), `_LIVE` (provisional tags and Hindi with a committed prefix; [live Hindi](README.md#live-hindi)), and `_FINAL` (`r`: the utterance's result).
Pointers in a record are valid only during the callback.

## Errors

Calls that can fail return 0 / -1 (`int`) or NULL (pointers). On failure:

- `const char* arc_last_error(void)` gives a message that names the file, field or component involved.
- `int arc_last_error_code(void)` gives the category, and `const char* arc_error_name(int code)` a short name.

Both are thread-local. Every `arc_at2_*` call clears them on entry, so read them on the same thread right after the
failing call.

| code | when |
|---|---|
| `ARC_E_ARG` (1) | a bad argument: NULL handle, unknown head, bad enum, `n < 0` |
| `ARC_E_MODEL` (2) | a model file missing, unreadable or malformed (the message has the path) |
| `ARC_E_VERSION` (3) | `MANIFEST.json` `min_libarc` is newer than this libarc |
| `ARC_E_UNSUPPORTED` (4) | not built in (Full or Large audio, or Hindi, without ONNX Runtime), or not possible this way (ASR from blobs) |
| `ARC_E_STATE` (5) | not now: a component not loaded, a second stream, a call while a stream is open, a finished stream |
| `ARC_E_NOMEM` (6) | out of memory |
| `ARC_E_RUNTIME` (7) | inference failed (an ONNX Runtime error) |
| `ARC_E_OTHER` (8) | anything else (and any failure of the older v1 calls) |

## Versions

When the folder, or a blob, has `MANIFEST.json`, `arc_at2_open` reads `model_version` and `min_libarc`. If
`min_libarc` is newer than `ARC_VERSION`, the open fails with `ARC_E_VERSION`:

```
model 1step Arc Full 2.1.0 needs libarc >= 1.8.0, but this libarc is 1.7.0: update libarc (rebuild from a newer
arc_transcriber, or a newer prebuilt release), or use a model bundle made for libarc 1.7.0
```

A manifest without the fields, or no manifest at all, loads as before (`model_version` `"unknown"`).

## Thread safety

- **Handles.** An `arc_at2` is not thread-safe. Make one call at a time on it: transcribe, tag_text, tag_words,
  set_names, set_hindi, set_lookahead, and the stream calls. At most one `arc_at2_stream` may be open on it at a time.
  A second `arc_at2_stream_open` fails with `ARC_E_STATE`, and so do the one-shot calls while a stream is open.
- **Concurrency.** Open one `arc_at2` per thread, or per live stream; the memory-mapped tag layer and linker are
  shared between handles by the OS, but ONNX Runtime loads its own copy of the speech and Hindi graphs for each handle. Or serialise the calls with your own lock. Distinct handles never share mutable state.
- **Results.** An `arc_result` is independent of the handle once returned. Any thread may read or free it.
- **Callbacks.** Stream callbacks run on the thread that called push / end_turn / finish, inside that call. Do not
  call into the same model or stream from a callback.
- **Errors.** `arc_last_error()` and `arc_last_error_code()` are per thread.
