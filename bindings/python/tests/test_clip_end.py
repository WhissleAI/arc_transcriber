"""The tags are read from the clip as it ends (1.8.5): every output against the original model's, on five cuts of the synthetic
example clip. Up to 1.8.4 the tags of 1step Arc Full were read with half a second of silence behind the clip, and these checks fail.
ARC_AT2_FULL_MODEL = the 1step Arc Full 2.1.0 bundle; skipped without it (or without ONNX Runtime).
    ARC_LIB=c/build/nft2/libarc.dylib ARC_AT2_FULL_MODEL=DIR python -m pytest bindings/python/tests/test_clip_end.py
The reference (data/clip_end_full_210.json) comes from the original model in PyTorch, with nothing added to the clip and the words
that libarc hears.
"""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import arc_at2  # noqa: E402

MODEL = os.environ.get("ARC_AT2_FULL_MODEL")
pytestmark = pytest.mark.skipif(not MODEL or arc_at2.backend() == "none", reason="ARC_AT2_FULL_MODEL not set, or no ONNX Runtime")
REF = json.loads((pathlib.Path(__file__).parent / "data" / "clip_end_full_210.json").read_text())
TOL = 0.01   # largest difference allowed for any probability
WAV = ROOT / "examples" / "example_synth.wav"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """the bundle without its calibration.json: raw scores, as the reference"""
    d = tmp_path_factory.mktemp("full")
    for f in pathlib.Path(MODEL).resolve().iterdir():
        if f.name != "calibration.json":
            (d / f.name).symlink_to(f)
    with arc_at2.Model(d, components=("asr", "tags")) as m:
        yield m


def cut(c):
    x = arc_at2.read_wav(WAV)
    a, b = c["from"], c["to"]
    return np.ascontiguousarray(x[a:b], np.float32)


def heads(result):
    assert len(result.utterances) == 1
    u = result.utterances[0]
    return [w.text for w in u.words], {k: h.p for k, h in u.heads.items()}


@pytest.mark.parametrize("c", REF["clips"], ids=lambda c: c["id"])
def test_every_output_equals_the_original(model, c):
    words, got = heads(model.transcribe(cut(c)))
    assert words == c["words"]
    off = {}
    for k, ref in c["heads"].items():
        ref = np.asarray(ref, np.float32)
        assert got[k].shape == ref.shape, k
        d = float(np.abs(got[k] - ref).max())
        if d > TOL:
            off[k] = round(d, 3)
    assert not off


def test_the_live_route_ends_the_same_way(model):
    """a finished stream reads its last tags without the silence too: the voice of the shortest cut, both routes"""
    x = cut(min(REF["clips"], key=lambda c: c["to"] - c["from"]))
    _, one = heads(model.transcribe(x))
    with model.stream(lookahead="70,13") as st:
        out = list(st.push(x) or []) + list(st.finish() or [])
    words, live = heads([e for e in out if e.kind == "final"][-1].result)
    assert words == [w for w in heads(model.transcribe(x))[0]]
    assert float(np.abs(one["gender"] - live["gender"]).max()) < 0.05


def test_the_library_says_how_it_reads_the_end(model):
    assert model.clip_end == "none"
