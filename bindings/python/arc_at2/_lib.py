"""ctypes declarations for the Arc Transcriber v2 part of libarc (c/include/arc.h, ABI 2). Internal: use arc_at2.Model.

The struct layouts below mirror arc.h field for field, to the last field: libarc reads the caller's config structs whole,
so a missing one makes it read whatever lies behind them. tests/test_struct_layout.py compares them with the header (part
of make -C c test); ARC_ABI_VERSION only catches a library that says it has another ABI (refused at load). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import ctypes as C
import os
import sys
from pathlib import Path

ABI_VERSION = 2
MIN_LIBARC = "1.7.0"   # arc_at2_open, arc_last_error_code, arc_at2_model_info; 1step Arc Mini (Moonshine asr/)

c_float_p = C.POINTER(C.c_float)
c_char_pp = C.POINTER(C.c_char_p)


class arc_tag(C.Structure):
    _fields_ = [("tag", C.c_char_p), ("word_begin", C.c_int), ("word_end", C.c_int), ("text", C.c_char_p)]


class arc_word(C.Structure):
    _fields_ = [("text", C.c_char_p), ("start", C.c_float), ("end", C.c_float), ("tag", C.c_char_p),
                ("tag_begin", C.c_int), ("conf", C.c_float), ("disfl", C.c_char_p), ("n_alts", C.c_int),
                ("alts", c_char_pp), ("alt_p", c_float_p)]


class arc_label(C.Structure):
    _fields_ = [("label", C.c_char_p), ("p", C.c_float)]


class arc_utt(C.Structure):
    _fields_ = [("start", C.c_float), ("end", C.c_float), ("text", C.c_char_p), ("n_tags", C.c_int),
                ("tags", C.POINTER(arc_tag)), ("device_directed", C.c_float), ("command_complete", C.c_float),
                ("intent", arc_label), ("act", arc_label), ("directed_head", C.c_float), ("n_words", C.c_int),
                ("words", C.POINTER(arc_word)), ("n_alts", C.c_int), ("alts", c_char_pp), ("alt_scores", c_float_p),
                ("decoder_text", C.c_char_p), ("directed", C.c_int), ("conf", C.c_float), ("clean_text", C.c_char_p),
                ("n_quantities", C.c_int), ("quantities", C.c_void_p), ("n_dropped", C.c_int),
                ("playback_leak", C.c_float), ("playback", C.c_int), ("tagger_json", C.c_char_p)]


class arc_name(C.Structure):
    _fields_ = [("start", C.c_float), ("end", C.c_float), ("tag", C.c_char_p), ("heard", C.c_char_p),
                ("entity", C.c_char_p), ("kb_index", C.c_int), ("state", C.c_char_p), ("p", C.c_float),
                ("model_entity", C.c_char_p), ("model_p", C.c_float), ("src", C.c_char_p), ("via", C.c_char_p),
                ("snap_score", C.c_float), ("span_p", C.c_float), ("show", C.c_int), ("n_words", C.c_int),
                ("words", C.POINTER(arc_word)), ("candidate", C.c_char_p), ("candidate_kb_index", C.c_int),
                ("candidate_p", C.c_float)]


class arc_event(C.Structure):
    _fields_ = [("label", C.c_char_p), ("start", C.c_float), ("end", C.c_float), ("p", C.c_float)]


class arc_result(C.Structure):
    _fields_ = [("n_utts", C.c_int), ("utts", C.POINTER(arc_utt)), ("n_events", C.c_int),
                ("events", C.POINTER(arc_event)), ("n_names", C.c_int), ("names", C.POINTER(arc_name)),
                ("n_numbers", C.c_int), ("numbers", C.c_void_p), ("audio_s", C.c_float), ("wall_ms", C.c_float)]


class arc_head(C.Structure):
    _fields_ = [("head", C.c_char_p), ("kind", C.c_char_p), ("n", C.c_int), ("labels", c_char_pp),
                ("rows", C.c_int), ("p", c_float_p), ("label", C.c_char_p), ("label_p", C.c_float)]


class arc_name_entry(C.Structure):
    _fields_ = [("name", C.c_char_p), ("kind", C.c_char_p), ("group", C.c_char_p), ("aliases", c_char_pp),
                ("n_aliases", C.c_int)]


class arc_ext_word(C.Structure):
    _fields_ = [("text", C.c_char_p), ("start", C.c_float), ("end", C.c_float)]


class arc_options(C.Structure):
    _fields_ = [("domain", C.c_char_p), ("one_utterance", C.c_int), ("beams", C.c_int), ("trunk", C.c_int),
                ("events", C.c_int), ("bias_names", C.c_int), ("words", C.c_int), ("names", C.c_int),
                ("numbers", C.c_int)]


class arc_at2_blob(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t)]


class arc_at2_config(C.Structure):
    _fields_ = [("components", C.c_int), ("heads", c_char_pp), ("n_heads", C.c_int), ("precision", C.c_int),
                ("threads", C.c_int), ("lookahead", C.c_char_p), ("hindi_beam", C.c_int),
                ("hindi_num_placeholders", C.c_int), ("load", C.c_int), ("blobs", C.POINTER(arc_at2_blob)),
                ("n_blobs", C.c_int), ("calibration", C.c_int), ("abstain", C.c_int)]


class arc_at2_info(C.Structure):
    _fields_ = [("dir", C.c_char_p), ("name", C.c_char_p), ("model_version", C.c_char_p),
                ("min_libarc", C.c_char_p), ("libarc_version", C.c_char_p), ("components", C.c_int),
                ("asr_on_first_use", C.c_int), ("lookahead", C.c_char_p), ("hindi_int8", C.c_int), ("load", C.c_int),
                ("threads", C.c_int), ("n_heads", C.c_int), ("n_heads_on", C.c_int), ("backend", C.c_char_p)]


class arc_at2_head_info(C.Structure):
    _fields_ = [("name", C.c_char_p), ("kind", C.c_char_p), ("n", C.c_int), ("labels", c_char_pp),
                ("enabled", C.c_int), ("computed", C.c_int)]


class arc_at2_stream_out(C.Structure):
    _fields_ = [("kind", C.c_int), ("id", C.c_int), ("start", C.c_float), ("end", C.c_float), ("text", C.c_char_p),
                ("words", C.POINTER(arc_ext_word)), ("n_words", C.c_int), ("r", C.POINTER(arc_result)),
                ("hindi", C.c_char_p), ("hindi_stable", C.c_char_p), ("audio_s", C.c_float), ("ms", C.c_float),
                ("stable", C.POINTER(C.c_ubyte))]


STREAM_FN = C.CFUNCTYPE(None, C.POINTER(arc_at2_stream_out), C.c_void_p)


class arc_at2_stream_config(C.Structure):
    _fields_ = [("lookahead", C.c_char_p), ("endpoint_ms", C.c_int), ("max_utt_s", C.c_float), ("hindi", C.c_int),
                ("hindi_beam", C.c_int), ("live_every_s", C.c_float), ("live_tags", C.c_int),
                ("tags_every_ms", C.c_int), ("no_names", C.c_int), ("no_events", C.c_int), ("on_output", STREAM_FN),
                ("user", C.c_void_p), ("raw_partial_tags", C.c_int), ("hold_margin", C.c_float),
                ("hold_updates", C.c_int), ("commit_s", C.c_float), ("utt_min_words", C.c_int),
                ("utt_pause_s", C.c_float), ("first_show", C.c_int)]


# arc.h constants
class arc_head_mark(C.Structure):
    _fields_ = [("head", C.c_char_p), ("tag", C.c_char_p), ("start", C.c_float), ("end", C.c_float), ("p", C.c_float),
                ("cutoff", C.c_float), ("marked", C.c_int)]


ASR, TAGS, LINKER, HINDI = 1, 2, 4, 8
PRECISION = {"auto": 0, "int8": 1, "fp32": 2}
LOAD = {"mmap": 0, "read": 1}
HINDI_MODE = {"off": 0, "final": 1, "live": 2}
OUT_KIND = {1: "partial", 2: "live", 3: "final", 4: "tags"}
E_ARG, E_MODEL, E_VERSION, E_UNSUPPORTED, E_STATE, E_NOMEM, E_RUNTIME, E_OTHER = range(1, 9)


def _candidates():
    """where libarc may be: ARC_LIB, arc_at2/lib/ (a copy shipped with the package), a prebuilt release's lib/ (run from
    its python/ folder), the checkout's c/build (pip install -e), $ARC_HOME/lib"""
    env = os.environ.get("ARC_LIB")
    if env:
        yield Path(env)
    names = ["libarc.dylib"] if sys.platform == "darwin" else ["libarc.so"]
    here = Path(__file__).resolve().parent
    for n in names:
        yield here / "lib" / n
        yield here.parent.parent / "lib" / n   # a prebuilt release: python/arc_at2 next to lib/
    for root in (here.parent.parent.parent / "c" / "build", here.parent.parent / "c" / "build"):
        for n in names:
            yield root / "nft2" / n   # built with ONNX Runtime (audio)
            yield root / n            # text tagging only
    home = os.environ.get("ARC_HOME")
    if home:
        for n in names:
            yield Path(home) / "lib" / n


_lib = None


def lib():
    global _lib
    if _lib is not None:
        return _lib
    env = os.environ.get("ARC_LIB")
    if env and not Path(env).is_file():
        raise OSError(f"ARC_LIB={env}: no such file (unset it to search the default places)")
    tried = []
    for p in _candidates():
        if p.is_file():
            try:
                L = C.CDLL(str(p))
                break
            except OSError as e:
                tried.append(f"{p}: {e}")
        else:
            tried.append(str(p))
    else:
        raise OSError("libarc not found. Build it with `make -C c shared ARC_ORT=/path/to/onnxruntime` (or without ARC_ORT "
                      "for text tagging only), or point ARC_LIB at libarc.dylib / libarc.so (a prebuilt release has it in "
                      "lib/). Looked in:\n  " + "\n  ".join(tried))
    _declare(L)
    abi = L.arc_abi_version()
    ver = L.arc_version().decode()
    if abi != ABI_VERSION:
        raise OSError(f"{p}: libarc ABI {abi}, this binding needs ABI {ABI_VERSION}")
    if L.arc_version_compare(ver.encode(), MIN_LIBARC.encode()) < 0:
        raise OSError(f"{p}: libarc {ver} is too old for this binding (needs >= {MIN_LIBARC}); rebuild it")
    L._path = str(p)
    _lib = L
    return L


def _declare(L):
    def f(name, res, *args):
        fn = getattr(L, name)
        fn.restype = res
        fn.argtypes = list(args)

    vp, i, cp, sz = C.c_void_p, C.c_int, C.c_char_p, C.c_size_t
    R = C.POINTER(arc_result)
    f("arc_abi_version", i)
    f("arc_version", cp)
    f("arc_version_compare", i, cp, cp)
    f("arc_last_error", cp)
    f("arc_last_error_code", i)
    f("arc_error_name", cp, i)
    f("arc_model_kind", i, cp)
    f("arc_nft2_backend", cp)
    f("arc_at2_config_default", None, C.POINTER(arc_at2_config))
    f("arc_at2_open", vp, cp, C.POINTER(arc_at2_config), C.c_char_p, sz)
    f("arc_at2_destroy", None, vp)
    f("arc_at2_model_info", i, vp, C.POINTER(arc_at2_info))
    f("arc_at2_n_heads", i, vp)
    f("arc_at2_head_desc", i, vp, i, C.POINTER(arc_at2_head_info))
    f("arc_at2_set_names", i, vp, C.POINTER(arc_name_entry), i)
    f("arc_at2_set_lookahead", i, vp, cp)
    if hasattr(L, "arc_at2_set_names_search"):
        f("arc_at2_set_names_search", i, vp, i)
    if hasattr(L, "arc_at2_set_listen"):
        f("arc_at2_set_listen", i, vp, C.c_float, C.c_float)
    f("arc_at2_transcribe", R, vp, c_float_p, sz, C.POINTER(arc_options))
    f("arc_at2_tag_text", R, vp, cp, C.POINTER(arc_options))
    f("arc_at2_tag_words", R, vp, c_float_p, i, C.POINTER(arc_ext_word), i, C.POINTER(arc_options))
    f("arc_result_free", None, R)
    f("arc_utt_heads", i, R, i, C.POINTER(C.POINTER(arc_head)))
    f("arc_utt_hindi", cp, R, i)
    if hasattr(L, "arc_utt_hindi_why"):   # libarc 1.8.4
        f("arc_utt_hindi_why", cp, R, i)
    f("arc_at2_stream_open", vp, vp, C.POINTER(arc_at2_stream_config))
    if hasattr(L, "arc_at2_set_sound_only"):   # libarc 1.8.3
        f("arc_at2_set_sound_only", i, vp, c_char_pp, i)
        f("arc_voiced_seconds", C.c_float, c_float_p, C.c_size_t, C.c_void_p)
    if hasattr(L, "arc_heads_open"):       # add-on heads
        f("arc_heads_open", vp, cp, i)
        f("arc_heads_listen", i, vp, c_float_p, sz, i, C.POINTER(C.POINTER(arc_head_mark)), C.POINTER(C.c_int))
        f("arc_heads_close", None, vp)
    if hasattr(L, "arc_at2_clip_end"):     # libarc 1.8.5
        f("arc_at2_clip_end", cp, vp)
    if hasattr(L, "arc_at2_word_cover"):   # libarc 1.8.3
        f("arc_at2_word_times", i, vp)
        f("arc_at2_word_cover", i, vp, C.POINTER(arc_ext_word), i, i, i, C.c_float, c_float_p, c_float_p)
    f("arc_at2_stream_push", i, vp, c_float_p, sz)
    f("arc_at2_stream_end_turn", i, vp)
    f("arc_at2_stream_finish", i, vp)
    f("arc_at2_stream_close", None, vp)
    f("arc_at2_stream_stats", None, vp, C.POINTER(C.c_double), C.POINTER(C.c_double))
