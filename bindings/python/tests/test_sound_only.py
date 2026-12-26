"""set_sound_only and voiced_seconds (libarc 1.8.3). The model check needs ARC_AT2_MODEL."""
import os

import numpy as np
import pytest

import arc_at2
from test_arc_at2 import MODEL, WAV, need_asr, need_model

pytestmark = pytest.mark.skipif(not hasattr(arc_at2._lib.lib(), "arc_at2_set_sound_only"), reason="needs libarc 1.8.3")


def test_voiced_seconds():
    t = np.arange(32000) / 16000
    assert arc_at2.voiced_seconds(np.zeros(32000, np.float32)) == 0
    assert arc_at2.voiced_seconds(np.random.RandomState(0).randn(32000).astype(np.float32) * 0.05) < 0.2
    assert arc_at2.voiced_seconds((0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)) > 1.8


@need_model
@need_asr
def test_only_named_heads_change():
    m = arc_at2.Model(MODEL, components=["asr", "tags"])
    p = lambda: {k: np.asarray(h.p).copy() for k, h in m.transcribe(str(WAV)).utterances[0].heads.items()}
    a = p()
    m.set_sound_only(["gender"])
    b = p()
    m.set_sound_only()
    c = p()
    assert not np.array_equal(a["gender"], b["gender"])
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "gender")
    assert all(np.array_equal(a[k], c[k]) for k in a)
    with pytest.raises(arc_at2.ArgumentError):
        m.set_sound_only(["ent"])
