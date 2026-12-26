"""Live Hindi: Model.stream(hindi="live") and typed text. Needs ARC_AT2_MODEL (a bundle with hindi/) and ONNX Runtime."""
from pathlib import Path

import numpy as np
import pytest

import arc_at2
from test_arc_at2 import MODEL, MOON, WAV, need_model, need_ort

pytestmark = [need_model, need_ort]


@pytest.fixture(scope="module")
def model():
    if not (Path(arc_at2.resolve_model(MODEL)) / "hindi" / "hindi_config.json").exists():
        pytest.skip("no hindi/ in the bundle")
    with arc_at2.Model(MODEL, components=["asr", "tags", "hindi"], threads=2) as m:
        yield m


def run(m, hindi, **kw):
    x = arc_at2.read_wav(WAV)   # all of it: on Large two updates in a row first agree after 12 s
    with m.stream(hindi=hindi, tags_every_ms=-1, **kw) as s:
        return list(s.feed(x[i:i + 1600] for i in range(0, x.size, 1600)))


def key(e, hindi=True):
    u = e.result.utterances[0] if e.result else None
    return (e.kind, e.id, e.text, e.start, e.end, e.audio_s, e.hindi if hindi else None,
            [(t.text, t.tag) for t in u.tags] if u else None,
            {k: np.asarray(h.p).tobytes() for k, h in u.heads.items()} if u else None)


def test_live(model):
    off, final, live = (run(model, h) for h in ("off", "final", "live"))
    assert [key(e) for e in final] == [key(e) for e in live if e.kind != "live"]
    assert [key(e, False) for e in off] == [key(e, False) for e in final]
    seen, last = {}, None
    for e in live:
        if e.kind != "live":
            continue
        assert e.hindi_stable is not None and e.result is not None
        assert e.hindi_stable.startswith(seen.get(e.id, ""))
        assert e.id in seen or e.hindi_stable == ""
        if MOON and last and last.id == e.id:
            assert e.text != last.text and e.audio_s >= last.audio_s + 0.999
        seen[e.id], last = e.hindi_stable, e
    assert seen and any(seen.values())
    assert all(e.hindi and e.hindi_stable == e.hindi for e in live if e.kind == "final")


def test_silence(model):
    with model.stream(hindi="live") as s:
        assert not [e for e in s.feed([np.zeros(16000, np.float32)] * 5) if e.kind == "live"]


def test_typed_text(model):
    r = model.tag_text("I will call you at five")
    assert any("\u0900" <= ch <= "\u097f" for ch in r.utterance.hindi)
