"""arc_at2: Arc Transcriber v2 in Python, a thin ctypes layer over libarc (c/include/arc.h arc_at2_*).

    import arc_at2
    m = arc_at2.Model("at2-v2-int8")            # a registry name (scripts/fetch_model.sh) or a model folder
    m.set_names(["Jabari Smith", ("Lakers", "team")])
    r = m.transcribe("clip.wav")                 # needs libarc built with ONNX Runtime
    print(r.utterance.text, [(t.tag, t.text) for t in r.utterance.tags], r.names)
    r = m.tag_text("call Jabari Smith at five")  # typed text: no ONNX Runtime needed

    h = arc_at2.Heads("at2-heads-voice")          # add-on heads: voice style and everyday sounds
    print(h.listen("clip.wav"))

    with m.stream(lookahead="70,1") as s:        # live
        for chunk in chunks:
            for ev in s.push(chunk):
                if ev.kind == "final": print(ev.text)
        s.finish()

Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE.
"""
from ._lib import MIN_LIBARC
from .heads import HeadMark, Heads
from .model import (ArcError, ArgumentError, Model, ModelError, StateError, Stream, UnsupportedError, VersionError,
                    read_wav, resolve_model, SAMPLE_RATE)
from .types import (Event, Head, HeadInfo, Label, ModelInfo, Name, Result, Span, StreamEvent, Utterance, Word)

__version__ = "0.1.0"


def libarc_version() -> str:
    """the loaded libarc's version (ARC_VERSION)"""
    from ._lib import lib
    return lib().arc_version().decode()


def voiced_seconds(audio) -> float:
    """seconds of voiced sound in 16 kHz mono audio (no model; silence and noise give 0; needs libarc 1.8.3)"""
    from ._lib import lib, c_float_p, E_UNSUPPORTED
    from .model import _audio
    if not hasattr(lib(), "arc_voiced_seconds"):
        raise UnsupportedError("voiced_seconds needs libarc 1.8.3", E_UNSUPPORTED)
    a = _audio(audio)
    return float(lib().arc_voiced_seconds(a.ctypes.data_as(c_float_p), a.size, None))


def backend() -> str:
    """the ONNX Runtime libarc was built with ("onnxruntime 1.23.2"), or "none" (text tagging only)"""
    from ._lib import lib
    return lib().arc_nft2_backend().decode()


__all__ = ["Heads", "HeadMark", "Model", "Stream", "Result", "Utterance", "Word", "Span", "Label", "Head", "Name", "Event", "StreamEvent",
           "HeadInfo", "ModelInfo", "ArcError", "ArgumentError", "ModelError", "VersionError", "UnsupportedError",
           "StateError", "read_wav", "resolve_model", "libarc_version", "voiced_seconds", "backend", "SAMPLE_RATE", "MIN_LIBARC"]
