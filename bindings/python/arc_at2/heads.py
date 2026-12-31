"""The add-on heads of the 1step Mini library (arc.h, "Add-on heads"): voice style and everyday sounds.

    import arc_at2
    h = arc_at2.Heads("at2-heads-voice")          # scripts/fetch_model.sh at2-heads-voice, or a heads folder
    for m in h.listen("clip.wav"):                # or 16 kHz mono float audio
        print(m.start, m.end, m.head, m.tag, m.p)

Needs libarc built with ONNX Runtime. They hear the sound by itself, so they run beside a Model or without one.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE.
"""
import ctypes as C
import sys
from dataclasses import dataclass

from . import _lib as L
from .model import ArcError, StateError, _audio, _enc, _raise, resolve_model


@dataclass
class HeadMark:
    head: str       # "sound", "style"
    tag: str        # "siren", "whisper"
    start: float    # seconds: the piece that was heard
    end: float
    p: float
    cutoff: float   # -1: switched off, never marked
    marked: bool


_libc = C.CDLL(None) if sys.platform != "win32" else C.cdll.msvcrt
_libc.free.argtypes = [C.c_void_p]


class Heads:
    """one heads folder, opened. One per thread."""

    def __init__(self, path="at2-heads-voice", threads: int = 1):
        self._h, self._lib = None, L.lib()
        if not hasattr(self._lib, "arc_heads_open"):
            raise ArcError("add-on heads are not in this libarc: rebuild it from this checkout", L.E_UNSUPPORTED)
        d = resolve_model(path)
        self._h = self._lib.arc_heads_open(_enc(d), threads)
        if not self._h:
            _raise(f"Heads({d})")

    def listen(self, audio, all: bool = False):
        """-> marks, head by head, piece by piece. all=True: every tag with its chance, marked or not"""
        if not self._h:
            raise StateError("these heads are closed", L.E_STATE)
        a = _audio(audio)
        out, n = C.POINTER(L.arc_head_mark)(), C.c_int()
        if self._lib.arc_heads_listen(self._h, a.ctypes.data_as(L.c_float_p), a.size, int(all), C.byref(out), C.byref(n)):
            _raise("listen")
        try:
            return [HeadMark(m.head.decode(), m.tag.decode(), m.start, m.end, m.p, m.cutoff, bool(m.marked))
                    for m in (out[i] for i in range(n.value))]
        finally:
            _libc.free(out)

    def close(self):
        if self._h:
            self._lib.arc_heads_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
