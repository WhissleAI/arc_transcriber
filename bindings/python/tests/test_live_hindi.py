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


@pytest.mark.parametrize("en, digits", [
    ("My number is five five five, zero one five, two six zero one.", "555, 015, 2601"),
    ("Please call 555-015-2601 and ask for the front desk.", "555-015-2601"),
    ("My phone number is double five five zero one five two six zero one.", "5550152601"),
    ("The last digits are ninety one oh five.", "91 05"),
    ("My card number is forty two seventeen eighty eight oh three.", "42 17 88 03"),
    ("Card number twelve oh six, eighty eight oh three.", "12 06, 88 03"),
    ("Your ticket number is 0047439 thank you.", "0047439"),
    ("I paid $1,250.50 for the repair.", "$1,250.50"),
])
def test_numbers_digit_for_digit(model, en, digits):
    u = model.tag_text(en).utterance
    assert digits in u.hindi and u.hindi_why is None
    assert sum(c.isdigit() for c in u.hindi) == sum(c.isdigit() for c in digits)


def test_more_numbers_than_markers(model):
    u = model.tag_text("The codes are 1201, 1302 and 1403. The others are 1504, 1605 and 1706.").utterance
    assert [d for d in ("1201", "1302", "1403", "1504", "1605", "1706") if d in u.hindi] == ["1201", "1302", "1403", "1504", "1605", "1706"]
    u = model.tag_text("codes 1201 for 1302 for 1403 for 1504 for 1605 for 1706 today").utterance
    assert u.hindi is None and u.hindi_why == "too_many_numbers"
