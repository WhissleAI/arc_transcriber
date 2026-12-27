"""arc_at2.Model: Arc Transcriber v2 through libarc (arc_at2_* in c/include/arc.h). Part of arc_transcriber
(Whissle Inc.), CC BY-NC 4.0; see LICENSE."""
import ctypes as C
import os
import wave
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Union

import numpy as np

from . import _lib as L
from .types import (Event, Head, HeadInfo, Label, ModelInfo, Name, Result, Span, StreamEvent, Utterance, Word)

SAMPLE_RATE = 16000
COMPONENTS = {"asr": L.ASR, "tags": L.TAGS, "linker": L.LINKER, "hindi": L.HINDI}


# ------------------------------------------------------------------ errors
class ArcError(Exception):
    """a libarc failure: .code is the ARC_E_* category (arc_last_error_code), str() the message"""

    def __init__(self, message, code=L.E_OTHER):
        super().__init__(message)
        self.code = code


class ArgumentError(ArcError, ValueError):
    pass


class ModelError(ArcError):
    """a model file missing, unreadable or malformed"""


class VersionError(ArcError):
    """the model bundle needs a newer libarc"""


class UnsupportedError(ArcError):
    """not built in (no ONNX Runtime) or not possible this way"""


class StateError(ArcError):
    """not now: a component not loaded, a stream already open or finished"""


_BY_CODE = {L.E_ARG: ArgumentError, L.E_MODEL: ModelError, L.E_VERSION: VersionError, L.E_UNSUPPORTED: UnsupportedError,
            L.E_STATE: StateError, L.E_NOMEM: MemoryError}


def _raise(what=""):
    lib = L.lib()
    code = lib.arc_last_error_code()
    msg = (lib.arc_last_error() or b"").decode("utf-8", "replace") or lib.arc_error_name(code).decode()
    cls = _BY_CODE.get(code, ArcError)
    if cls is MemoryError:
        raise MemoryError(msg)
    raise cls(f"{what}: {msg}" if what else msg, code)


def _s(b):
    return b.decode("utf-8", "replace") if b is not None else None


def _enc(s):
    return s.encode("utf-8") if s is not None else None


# ------------------------------------------------------------------ model folder
def resolve_model(name_or_dir: Union[str, os.PathLike]) -> str:
    """a folder as it is; a registry name (at2-v2-int8) -> ${ARC_MODEL_HOME:-~/.cache/arc}/NAME, as
    scripts/fetch_model.sh fills it"""
    s = str(name_or_dir)
    p = Path(s).expanduser()
    if "/" in s or p.is_dir():
        return str(p)
    home = Path(os.environ.get("ARC_MODEL_HOME") or Path.home() / ".cache" / "arc")
    d = home / s
    if (d / ".complete").exists() or (d / "tags" / "tags.json").exists():
        return str(d)
    raise ModelError(f"model '{s}' is not in the cache ({d}). Fetch it first:\n  scripts/fetch_model.sh {s}\n"
                     f"or pass the model folder's path.", L.E_MODEL)


def read_wav(path) -> np.ndarray:
    """a WAV file (PCM 16 / 24 / 32-bit or 32-bit float, any channels) -> 16 kHz mono float32. Other rates need
    resampling first (soundfile + a resampler, or ffmpeg -ar 16000)."""
    with open(path, "rb") as f:
        head = f.read(64)
    fmt = int.from_bytes(head[20:22], "little") if head[:4] == b"RIFF" else 0
    if fmt == 3:   # IEEE float: the wave module refuses it
        return _read_float_wav(path)
    with wave.open(str(path), "rb") as w:
        rate, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    else:
        raise ArgumentError(f"{path}: {8 * sw}-bit PCM is not supported", L.E_ARG)
    x = x.reshape(-1, ch).mean(axis=1) if ch > 1 else x
    if rate != SAMPLE_RATE:
        raise ArgumentError(f"{path}: {rate} Hz; Arc Transcriber v2 takes 16 kHz (resample first)", L.E_ARG)
    return np.ascontiguousarray(x, dtype=np.float32)


def _read_float_wav(path):
    data = Path(path).read_bytes()
    pos, rate, ch, pcm = 12, 0, 1, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            ch = int.from_bytes(body[2:4], "little")
            rate = int.from_bytes(body[4:8], "little")
        elif cid == b"data":
            pcm = np.frombuffer(body[:len(body) // 4 * 4], "<f4")
        pos += 8 + size + (size & 1)
    if pcm is None:
        raise ArgumentError(f"{path}: no data chunk", L.E_ARG)
    if rate != SAMPLE_RATE:
        raise ArgumentError(f"{path}: {rate} Hz; Arc Transcriber v2 takes 16 kHz (resample first)", L.E_ARG)
    x = pcm.reshape(-1, ch).mean(axis=1) if ch > 1 else pcm
    return np.ascontiguousarray(x, dtype=np.float32)


def _audio(x) -> np.ndarray:
    if isinstance(x, (str, os.PathLike)):
        return read_wav(x)
    a = np.asarray(x)
    if a.dtype == np.int16:
        a = a.astype(np.float32) / 32768.0
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.ndim == 2:   # (n, channels)
        a = np.ascontiguousarray(a.mean(axis=1), dtype=np.float32)
    if a.ndim != 1:
        raise ArgumentError("audio: a 1-D array of 16 kHz samples (or (n, channels)), or a WAV path", L.E_ARG)
    return a


# ------------------------------------------------------------------ result conversion
def _words(ptr, n, typed=False):
    out = []
    for i in range(n):
        w = ptr[i]
        t = w.start >= 0 and not typed
        out.append(Word(_s(w.text), float(w.start) if t else None, float(w.end) if t else None, _s(w.tag), bool(w.tag_begin)))
    return out


def _result(lib, rp, typed=False) -> Result:
    r = rp.contents
    utts = []
    for i in range(r.n_utts):
        u = r.utts[i]
        words = _words(u.words, u.n_words, typed)
        tags = [Span(_s(u.tags[k].tag), u.tags[k].word_begin, u.tags[k].word_end, _s(u.tags[k].text)) for k in range(u.n_tags)]
        hp = C.POINTER(L.arc_head)()
        nh = lib.arc_utt_heads(rp, i, C.byref(hp))
        heads = {}
        for k in range(nh):
            h = hp[k]
            labels = [_s(h.labels[c]) for c in range(h.n)]
            p = np.ctypeslib.as_array(h.p, shape=(h.rows * h.n,)).reshape(h.rows, h.n).copy() if h.rows and h.n else np.zeros((0, h.n), np.float32)
            heads[_s(h.head)] = Head(_s(h.head), _s(h.kind), labels, p, _s(h.label), float(h.label_p))
        hindi = _s(lib.arc_utt_hindi(rp, i))
        why = _s(lib.arc_utt_hindi_why(rp, i)) if hasattr(lib, "arc_utt_hindi_why") else None
        utts.append(Utterance(_s(u.text) or "", float(u.start), float(u.end), words, tags,
                              Label(_s(u.intent.label), float(u.intent.p)) if u.intent.label else None,
                              Label(_s(u.act.label), float(u.act.p)) if u.act.label else None, heads, hindi, why))
    names = []
    for i in range(r.n_names):
        x = r.names[i]
        t = x.start >= 0 and not typed
        names.append(Name(_s(x.heard), _s(x.tag), _s(x.state), _s(x.entity), x.kb_index, float(x.p),
                          float(x.start) if t else None, float(x.end) if t else None, _s(x.via)))
    events = [Event(_s(r.events[i].label), float(r.events[i].start), float(r.events[i].end), float(r.events[i].p))
              for i in range(r.n_events)]
    return Result(utts, names, events, float(r.audio_s), float(r.wall_ms))


def _name_entries(names):
    """names: "Jabari Smith", ("Lakers", "team"), {"name", "kind", "group", "aliases"}"""
    rows = []
    for x in names:
        if isinstance(x, str):
            rows.append({"name": x})
        elif isinstance(x, dict):
            rows.append(x)
        else:
            x = list(x)
            rows.append({"name": x[0], "kind": x[1] if len(x) > 1 else None, "aliases": x[2] if len(x) > 2 else ()})
    keep = []   # the encoded strings must live through the call
    arr = (L.arc_name_entry * max(1, len(rows)))()
    for i, d in enumerate(rows):
        al = [_enc(a) for a in (d.get("aliases") or ())]
        aa = (C.c_char_p * max(1, len(al)))(*al)
        keep.append(aa)
        arr[i] = L.arc_name_entry(_enc(d["name"]), _enc(d.get("kind")), _enc(d.get("group")), aa, len(al))
    return arr, len(rows), keep


# ------------------------------------------------------------------ model
class Model:
    """Arc Transcriber v2.

        m = Model("at2-v2-int8")                                    # or a folder path
        m = Model(path, components=("asr", "tags"), heads=["ent", "intent2"])
        r = m.transcribe("clip.wav");  r.utterance.text, r.utterance.tags, r.names
        r = m.tag_text("call Jabari Smith at five")                 # typed text: no ONNX Runtime needed

    components: any of "asr", "tags", "linker", "hindi"; None = tags + linker, ASR on first audio call (when built in).
    heads: tag heads to compute and report (None = all; see Model.catalog()). hindi=True adds "hindi" to the components.
    precision "auto" | "int8" | "fp32"; load "mmap" | "read"; lookahead "70,1" (160 ms) | "70,6" (560 ms) | None.
    blobs: {"tags/tags.json": bytes, ...} to load the C parts from memory (dir may then be None).

    One call at a time per Model, and one open stream; use one Model per thread (see c/include/arc.h)."""

    def __init__(self, model: Union[str, os.PathLike, None] = None, *, components: Optional[Sequence[str]] = None,
                 heads: Optional[Sequence[str]] = None, hindi: bool = False, threads: int = 4,
                 lookahead: Optional[str] = None, precision: str = "auto", load: str = "mmap", hindi_beam: int = 0,
                 hindi_numbers: Optional[bool] = None, blobs: Optional[dict] = None):
        self._lib = lib = L.lib()
        self._h = None
        self._stream = None
        cfg = L.arc_at2_config()
        lib.arc_at2_config_default(C.byref(cfg))
        d = resolve_model(model) if model is not None else None
        comp = set(components) if components is not None else set()
        if hindi:
            if components is None:   # the defaults plus Hindi; the ASR too when it can load
                comp = {"tags", "linker", "hindi"}
                ac = Path(d) / "asr" / "config.json" if d else None
                if ac and ac.exists() and (lib.arc_nft2_backend() != b"none" or "arc-at2-asr-moonshine" in ac.read_text()):
                    comp.add("asr")   # 1step Arc Mini's ASR is libarc C: no ONNX Runtime needed
            else:
                comp.add("hindi")
        bad = comp - set(COMPONENTS)
        if bad:
            raise ArgumentError(f"components: unknown {sorted(bad)} (asr, tags, linker, hindi)", L.E_ARG)
        cfg.components = sum(COMPONENTS[c] for c in comp)
        self._keep = []
        if heads is not None:
            hs = [_enc(h) for h in heads]
            arr = (C.c_char_p * max(1, len(hs)))(*hs)
            self._keep.append(arr)
            cfg.heads, cfg.n_heads = C.cast(arr, L.c_char_pp), len(hs)
            if not hs:
                raise ArgumentError("heads: an empty list (None = all heads)", L.E_ARG)
        if precision not in L.PRECISION:
            raise ArgumentError(f"precision: {precision!r} (auto, int8, fp32)", L.E_ARG)
        if load not in L.LOAD:
            raise ArgumentError(f"load: {load!r} (mmap, read)", L.E_ARG)
        cfg.precision = L.PRECISION[precision]
        cfg.load = L.LOAD[load]
        cfg.threads = int(threads)
        if lookahead:
            cfg.lookahead = _enc(lookahead)
        cfg.hindi_beam = int(hindi_beam)
        cfg.hindi_num_placeholders = -1 if hindi_numbers is None else int(bool(hindi_numbers))
        if blobs:
            arr = (L.arc_at2_blob * len(blobs))()
            for i, (k, v) in enumerate(blobs.items()):
                buf = C.create_string_buffer(bytes(v), len(v))   # libarc uses the bytes in place: keep them alive
                self._keep.append(buf)
                arr[i] = L.arc_at2_blob(_enc(k), C.cast(buf, C.c_void_p), len(v))
            self._keep.append(arr)
            cfg.blobs, cfg.n_blobs = arr, len(blobs)
        err = C.create_string_buffer(1024)
        h = lib.arc_at2_open(_enc(d), C.byref(cfg), err, len(err))
        if not h:
            _raise(f"Model({model!r})")
        self._h = h

    # lifecycle
    def close(self):
        if self._stream is not None:
            self._stream.close()
        if self._h:
            self._lib.arc_at2_destroy(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _handle(self):
        if not self._h:
            raise StateError("the model is closed", L.E_STATE)
        return self._h

    # introspection
    @property
    def info(self) -> ModelInfo:
        i = L.arc_at2_info()
        if self._lib.arc_at2_model_info(self._handle(), C.byref(i)):
            _raise("info")
        comps = [k for k, v in COMPONENTS.items() if i.components & v]
        return ModelInfo(_s(i.dir), _s(i.name), _s(i.model_version), _s(i.min_libarc), _s(i.libarc_version), comps,
                         bool(i.asr_on_first_use), _s(i.lookahead), None if i.hindi_int8 < 0 else bool(i.hindi_int8),
                         "read" if i.load else "mmap", i.threads, i.n_heads, i.n_heads_on, _s(i.backend), self._lib._path)

    @property
    def clip_end(self) -> str:
        """what the tags hear at the end of a clip: "none" (nothing added) or, for 1step Arc Full and Large before libarc 1.8.5,
        "silence_0.5s". Scores of the two ways differ, so a calibration must come from the same one"""
        if hasattr(self._lib, "arc_at2_clip_end"):
            return _s(self._lib.arc_at2_clip_end(self._handle()))
        return "none" if "moonshine" in (Path(self.info.dir) / "asr/config.json").read_text(errors="replace") else "silence_0.5s"

    def catalog(self) -> List[HeadInfo]:
        """every tag head of the model with its labels (enabled or not)"""
        out = []
        for k in range(self._lib.arc_at2_n_heads(self._handle())):
            d = L.arc_at2_head_info()
            if self._lib.arc_at2_head_desc(self._h, k, C.byref(d)):
                _raise("catalog")
            out.append(HeadInfo(_s(d.name), _s(d.kind), [_s(d.labels[c]) for c in range(d.n)], bool(d.enabled), bool(d.computed)))
        return out

    # configuration
    def set_names(self, names: Iterable):
        """the names list linked against (entries: "Name", (name, kind[, aliases]) or {"name", "kind", "group",
        "aliases"}); [] clears it"""
        arr, n, keep = _name_entries(list(names))
        if self._lib.arc_at2_set_names(self._handle(), arr if n else None, n):
            _raise("set_names")

    def set_names_search(self, on: bool = True):
        """look for the names list in all words, not only in tagged names (medicines, products, part names ...). The
        text never changes: each name keeps the words as heard beside the list entry; state "abstain" = unsure."""
        if not hasattr(self._lib, "arc_at2_set_names_search"):
            raise UnsupportedError("set_names_search is not in this libarc", L.E_UNSUPPORTED)
        if self._lib.arc_at2_set_names_search(self._handle(), int(on)):
            _raise("set_names_search")

    def set_listen(self, start: float = 2.0, cont: float = 3.0):
        """experimental, medicine lists only: finished utterances are read a second time with the names of set_names in
        mind; listed names found there come back as links (src "listen") beside the words as heard. The transcript never
        changes. 0, 0 = off (the default)."""
        if not hasattr(self._lib, "arc_at2_set_listen"):
            raise UnsupportedError("set_listen is not in this libarc", L.E_UNSUPPORTED)
        if self._lib.arc_at2_set_listen(self._handle(), start, cont):
            _raise("set_listen")

    def set_lookahead(self, lookahead: Optional[str]):
        if self._lib.arc_at2_set_lookahead(self._handle(), _enc(lookahead)):
            _raise("set_lookahead")

    def set_sound_only(self, heads: Iterable[str] = ()):
        """read these heads (e.g. "gender", "syn") from the sound alone, by a second pass without the words; () = off"""
        if not hasattr(self._lib, "arc_at2_set_sound_only"):
            raise UnsupportedError("set_sound_only needs libarc 1.8.3", L.E_UNSUPPORTED)
        hs = [_enc(h) for h in ([heads] if isinstance(heads, str) else heads)]
        if self._lib.arc_at2_set_sound_only(self._handle(), (C.c_char_p * max(1, len(hs)))(*hs), len(hs)):
            _raise("set_sound_only")

    @property
    def word_times_corrected(self) -> bool:
        """True when the package states how late its recogniser writes words, so that word times are corrected for it.
        False: starts from 1step Arc Full and Large are late (see docs/v2/README.md)."""
        return hasattr(self._lib, "arc_at2_word_times") and bool(self._lib.arc_at2_word_times(self._handle()))

    def word_cover(self, words, first: int, last: Optional[int] = None, *, audio_s: float = 0.0) -> tuple:
        """(from, to) in seconds: the sound that very likely holds words[first..last] (inclusive) whole, for muting.
        words: all words of the recording in order, as this model returned them (Word, or (text, start, end)); audio_s:
        the length of the recording. Wider than the words' own times, and no guarantee. Raises UnsupportedError when the
        package has no measured margins: do not mute by word times then."""
        if not hasattr(self._lib, "arc_at2_word_cover"):
            raise UnsupportedError("word_cover needs libarc 1.8.3", L.E_UNSUPPORTED)
        ws = [(w.text, w.start, w.end) if hasattr(w, "text") else tuple(w) for w in words]
        arr = (L.arc_ext_word * max(1, len(ws)))(*[L.arc_ext_word(_enc(t), -1.0 if a is None else a, -1.0 if b is None else b)
                                                   for t, a, b in ws])
        a, b = C.c_float(), C.c_float()
        if self._lib.arc_at2_word_cover(self._handle(), arr, len(ws), first, first if last is None else last, audio_s,
                                        C.byref(a), C.byref(b)):
            _raise("word_cover")
        return a.value, b.value

    # one-shot calls
    def transcribe(self, audio, *, names: bool = True, events: bool = True) -> Result:
        """one utterance of 16 kHz mono audio (a WAV path, float32 / int16 array): words with times, tags, heads, names,
        events, Hindi (if on). Long recordings: use stream() (utterances are cut at pauses)."""
        a = _audio(audio)
        o = L.arc_options(names=int(names), events=int(events), trunk=1)
        rp = self._lib.arc_at2_transcribe(self._handle(), a.ctypes.data_as(L.c_float_p), a.size, C.byref(o))
        return self._take(rp, "transcribe")

    def tag_text(self, text: str, *, names: bool = True) -> Result:
        """typed text (split on spaces): tags, utterance heads, names; no audio heads, no times"""
        o = L.arc_options(names=int(names), events=0, trunk=1)
        rp = self._lib.arc_at2_tag_text(self._handle(), _enc(text), C.byref(o))
        return self._take(rp, "tag_text", typed=True)

    def tag_words(self, words: Sequence, *, names: bool = True) -> Result:
        """another recogniser's words: strings, or (text, start, end) in seconds"""
        ws = (L.arc_ext_word * max(1, len(words)))()
        keep, typed = [], True
        for i, w in enumerate(words):
            if isinstance(w, str):
                t, s, e = w, -1.0, -1.0
            else:
                t, s, e = w[0], float(w[1]), float(w[2])
                typed = False
            b = _enc(t)
            keep.append(b)
            ws[i] = L.arc_ext_word(b, s, e)
        o = L.arc_options(names=int(names), events=0, trunk=1)
        rp = self._lib.arc_at2_tag_words(self._handle(), None, 0, ws, len(words), C.byref(o))
        return self._take(rp, "tag_words", typed=typed)

    def _take(self, rp, what, typed=False):
        if not rp:
            _raise(what)
        try:
            return _result(self._lib, rp, typed)
        finally:
            self._lib.arc_result_free(rp)

    # streaming
    def stream(self, *, lookahead: Optional[str] = None, endpoint_ms: int = 0, max_utt_s: float = 0,
               hindi: str = "off", hindi_beam: int = 0, live_every_s: float = 0, live_tags: bool = False,
               tags_every_ms: int = 0, names: bool = True, events: bool = True,
               on_event: Optional[Callable[[StreamEvent], None]] = None) -> "Stream":
        """a live stream over one continuous audio input (needs the ASR). push() returns the records it produced (and
        calls on_event for each); finish() flushes the last utterance. Use as a context manager."""
        return Stream(self, lookahead, endpoint_ms, max_utt_s, hindi, hindi_beam, live_every_s, live_tags,
                      tags_every_ms, names, events, on_event)


class Stream:
    """see Model.stream. One open stream per Model."""

    def __init__(self, model, lookahead, endpoint_ms, max_utt_s, hindi, hindi_beam, live_every_s, live_tags,
                 tags_every_ms, names, events, on_event):
        if hindi not in L.HINDI_MODE:
            raise ArgumentError(f"hindi: {hindi!r} (off, final, live)", L.E_ARG)
        self._m = model
        self._lib = model._lib
        self._on_event = on_event
        self._pending: List[StreamEvent] = []
        self._exc = None
        self._cb = L.STREAM_FN(self._callback)   # kept alive as long as the stream
        c = L.arc_at2_stream_config(_enc(lookahead), int(endpoint_ms), float(max_utt_s), L.HINDI_MODE[hindi],
                                    int(hindi_beam), float(live_every_s), int(live_tags), int(tags_every_ms),
                                    int(not names), int(not events), self._cb, None)
        self._cfg = c
        self._s = self._lib.arc_at2_stream_open(model._handle(), C.byref(c))
        if not self._s:
            _raise("stream")
        model._stream = self

    def _callback(self, op, user):
        try:
            o = op.contents
            words = [Word(_s(o.words[i].text), float(o.words[i].start), float(o.words[i].end)) for i in range(o.n_words)]
            res = _result(self._lib, o.r) if o.r else None
            stable = [bool(o.stable[i]) for i in range(o.n_words)] if o.stable else None
            ev = StreamEvent(L.OUT_KIND.get(o.kind, str(o.kind)), o.id, _s(o.text) or "", float(o.start), float(o.end),
                             words, res, _s(o.hindi), _s(o.hindi_stable), stable, float(o.audio_s), float(o.ms))
            self._pending.append(ev)
            if self._on_event:
                self._on_event(ev)
        except BaseException as e:   # never unwind through C; re-raised after the call returns
            if self._exc is None:
                self._exc = e

    def _drain(self, rc, what):
        out, self._pending = self._pending, []
        if self._exc is not None:
            e, self._exc = self._exc, None
            raise e
        if rc:
            _raise(what)
        return out

    def _handle(self):
        if not self._s:
            raise StateError("the stream is closed", L.E_STATE)
        return self._s

    def push(self, audio) -> List[StreamEvent]:
        """16 kHz mono samples (float32 / int16 array, any length)"""
        a = _audio(audio)
        rc = self._lib.arc_at2_stream_push(self._handle(), a.ctypes.data_as(L.c_float_p), a.size)
        return self._drain(rc, "push")

    def end_turn(self) -> List[StreamEvent]:
        """close the open utterance now (push-to-talk released)"""
        return self._drain(self._lib.arc_at2_stream_end_turn(self._handle()), "end_turn")

    def finish(self) -> List[StreamEvent]:
        """end of audio: the tail, the last FINAL"""
        return self._drain(self._lib.arc_at2_stream_finish(self._handle()), "finish")

    def feed(self, chunks: Iterable, finish: bool = True) -> Iterator[StreamEvent]:
        """push every chunk, yielding records as they come; then finish()"""
        for ch in chunks:
            yield from self.push(ch)
        if finish:
            yield from self.finish()

    def stats(self):
        """(compute seconds, audio seconds) so far: real-time factor = audio / compute"""
        cs, au = C.c_double(), C.c_double()
        self._lib.arc_at2_stream_stats(self._handle(), C.byref(cs), C.byref(au))
        return cs.value, au.value

    def close(self):
        if self._s:
            self._lib.arc_at2_stream_close(self._s)
            self._s = None
            if self._m._stream is self:
                self._m._stream = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
