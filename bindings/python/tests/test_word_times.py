"""Word times: the calibration.json "word_times" section and Model.word_cover. Needs ARC_AT2_MODEL and ONNX Runtime."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import arc_at2
from test_arc_at2 import MODEL, MOON, WAV, need_model, need_ort

pytestmark = [need_model, need_ort]
LATE = dict(start_late_s=0.4, end_late_s=0.5, len_s=0.1, len_letter_s=0.06, cover_before_s=0.3, cover_after_s=0.6, cover_pause_s=1.0)


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """the same package without and with the section"""
    src, out = Path(arc_at2.resolve_model(MODEL)), []
    p = src / "calibration.json"
    cal = json.loads(p.read_text()) if p.exists() else {"format": "arc-at2-calibration", "version": 1, "paths": {}}
    for name, wt in (("old", None), ("new", LATE)):
        d = tmp_path_factory.mktemp(name)
        for f in src.iterdir():
            if f.name != "calibration.json":
                os.symlink(f, d / f.name)
        c = {k: v for k, v in cal.items() if k != "word_times"}
        (d / "calibration.json").write_text(json.dumps(dict(c, word_times=wt) if wt else c))
        out.append(arc_at2.Model(d, components=["asr", "tags"], threads=2))
    yield out
    for m in out:
        m.close()


def words(m, live, n_s=12):
    x = arc_at2.read_wav(WAV)[: n_s * 16000]
    if not live:
        r = m.transcribe(x)
        return [(w.text, w.start, w.end) for u in r.utterances for w in u.words], r.utterances, x.size / 16000
    with m.stream(tags_every_ms=-1) as s:
        ev = [e for e in s.feed(x[i:i + 1600] for i in range(0, x.size, 1600)) if e.kind == "final"]
    return [(w.text, w.start, w.end) for e in ev for w in e.words], [e.result.utterances[0] for e in ev], x.size / 16000


@pytest.mark.parametrize("live", [False, True])
def test_correction(two, live):
    old, new = two
    (a, ua, dur), (b, ub, _) = words(old, live), words(new, live)
    assert not old.word_times_corrected
    assert new.word_times_corrected
    assert [w[0] for w in a] == [w[0] for w in b] and len(a) > 5
    for u, v in zip(ua, ub):   # the times change nothing else
        assert [(t.text, t.tag) for t in u.tags] == [(t.text, t.tag) for t in v.tags]
        assert all(np.array_equal(u.heads[k].p, v.heads[k].p) for k in u.heads)
    if MOON:   # Mini aligns its words to the sound: no delay to correct
        assert a == b
        return
    for i, ((_, s0, e0), (_, s1, e1)) in enumerate(zip(a, b)):
        assert 0 <= s1 <= e1 <= dur + 1e-3
        assert s1 <= s0 and (s1 == pytest.approx(max(0, s0 - 0.4), abs=1e-3) or (i and s1 == pytest.approx(b[i - 1][2], abs=1e-3)))
        if i:
            assert s1 >= b[i - 1][1] and s1 >= b[i - 1][2] - 1e-3


def test_live_display_unchanged(two):
    """the tags shown while someone speaks depend on when a word was written, so the correction must not move them"""
    if MOON:
        pytest.skip("1step Arc Mini has no tag records")
    x, out = arc_at2.read_wav(WAV)[: 12 * 16000], []
    for m in two:
        with m.stream() as s:
            ev = list(s.feed(x[i:i + 1600] for i in range(0, x.size, 1600)))
        out.append([(e.kind, e.text, list(e.stable or []), [(t.text, t.tag) for t in e.result.utterances[0].tags] if e.result else None)
                    for e in ev])
    assert out[0] == out[1] and any(e[0] == "tags" for e in out[0])


def test_per_lookahead(tmp_path):
    """the delay depends on the lookahead: only a measured one is corrected"""
    if MOON:
        pytest.skip("1step Arc Mini has no lookahead")
    src = Path(arc_at2.resolve_model(MODEL))
    for f in src.iterdir():
        if f.name != "calibration.json":
            os.symlink(f, tmp_path / f.name)
    (tmp_path / "calibration.json").write_text(json.dumps(
        {"format": "arc-at2-calibration", "version": 1, "paths": {}, "word_times": {"lookahead": {"70,6": LATE}}}))
    x = arc_at2.read_wav(WAV)[: 6 * 16000]
    for comps in (["asr", "tags"], ["asr"]):   # with and without the tag layer
        with arc_at2.Model(tmp_path, components=comps, threads=2, lookahead="70,1") as m:
            assert not m.word_times_corrected
            w = [v for u in m.transcribe(x).utterances for v in u.words]
            with pytest.raises(arc_at2.UnsupportedError):
                m.word_cover(w, 0)
            m.set_lookahead("70,6")
            assert m.word_times_corrected
            v = m.transcribe(x).utterances[0].words
            assert m.word_cover(v, 0, audio_s=6)[1] > v[0].end
            with arc_at2.Model(src, components=comps, threads=2, lookahead="70,6") as o:
                raw = o.transcribe(x).utterances[0].words
            assert [a.text for a in raw] == [b.text for b in v]
            assert v[-1].start == pytest.approx(raw[-1].start - 0.4, abs=1e-3)


def test_cover(two):
    old, new = two
    w, _, dur = words(new, False)
    for i in range(len(w)):
        a, b = new.word_cover(w, i, audio_s=dur)
        assert 0 <= a <= max(0, w[i][1] - 0.3) + 1e-3
        assert min(dur, w[i][2] + 0.6) - 1e-3 <= b <= dur + 1e-3
        assert w[i][1] - a <= 1.0 + 1e-3 and b - w[i][2] <= 1.0 + 1e-3
    a, b = new.word_cover(w, 1, 3, audio_s=dur)
    assert a == new.word_cover(w, 1, audio_s=dur)[0] and b == new.word_cover(w, 3, audio_s=dur)[1]
    with pytest.raises(arc_at2.UnsupportedError):
        old.word_cover(w, 0)
    with pytest.raises(arc_at2.ArcError):
        new.word_cover(w, len(w))
