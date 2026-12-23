"""Early-layer branches (1step Arc Full, tags.json "early" + asr/config.json "early_layers"): the bundle checks and the
stream's frame alignment. ARC_AT2_EARLY_MODEL = a Full bundle with the branches; skipped without it (or without ONNX Runtime).
    ARC_LIB=c/build/nft2/libarc.dylib ARC_AT2_EARLY_MODEL=DIR [ARC_AT2_PLAIN_MODEL=DIR] python -m pytest bindings/python/tests/test_early_layers.py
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

MODEL = os.environ.get("ARC_AT2_EARLY_MODEL")
PLAIN = os.environ.get("ARC_AT2_PLAIN_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="ARC_AT2_EARLY_MODEL not set")
WAV = ROOT / "examples" / "example_synth.wav"
HEADS = ("events", "ast", "emo", "ta_styles", "chg")


def variant(tmp, asr=None, tags=None, edit=None):
    """a copy of the bundle by links, with other asr/ or tags/ folders, or one JSON file edited"""
    d = tmp / "m"
    d.mkdir()
    for f in ("MANIFEST.json",):
        (d / f).write_text((pathlib.Path(MODEL) / f).read_text())
    for part, src in (("asr", asr or MODEL), ("tags", tags or MODEL)):
        (d / part).mkdir()
        for f in (pathlib.Path(src) / part).iterdir():
            (d / part / f.name).symlink_to(f.resolve())
    if edit:
        rel, fn = edit
        j = json.loads((d / rel).read_text())
        fn(j)
        (d / rel).unlink()
        (d / rel).write_text(json.dumps(j))
    return str(d)


def fails(d, *words):
    with pytest.raises(arc_at2.ArcError) as e:
        with arc_at2.Model(d, components=["asr", "tags"]) as m:
            m.transcribe(str(WAV))
    assert all(w in str(e.value) for w in words), str(e.value)


def test_tags_ask_for_layers_the_asr_does_not_export(tmp_path):
    fails(variant(tmp_path, edit=("asr/config.json", lambda j: j.pop("early_layers"))), "early encoder layers", "different model bundles")


def test_other_layers(tmp_path):
    fails(variant(tmp_path, edit=("tags/tags.json", lambda j: j["early"].update(layers=[2, 6]))), "early encoder layers")


def test_graph_without_the_output(tmp_path):
    fails(variant(tmp_path, edit=("asr/config.json", lambda j: j["early_layers"].update(outputs=["layer_2", "layer_9"]))), "layer_9", "no output")


def test_unknown_branch_version(tmp_path):
    fails(variant(tmp_path, edit=("tags/tags.json", lambda j: j["early"].update(version=2))), "version 2", "update libarc")


def test_unknown_branch_head(tmp_path):
    fails(variant(tmp_path, edit=("tags/tags.json", lambda j: j["early"]["ev_tap"].update(heads=["events", "nope"]))), "nope")


def test_early_width(tmp_path):
    fails(variant(tmp_path, edit=("tags/tags.json", lambda j: j["early"]["head_pool"].update(d=64))), "head_pool")


@pytest.mark.skipif(not PLAIN, reason="ARC_AT2_PLAIN_MODEL not set")
def test_parts_of_another_bundle(tmp_path):
    fails(variant(tmp_path, asr=PLAIN), "early encoder layers", "different model bundles")


def test_branches_change_only_their_heads(tmp_path):
    x = arc_at2.read_wav(str(WAV))
    d = variant(tmp_path, edit=("tags/tags.json", lambda j: j.pop("early")))
    with arc_at2.Model(MODEL, components=["asr", "tags"]) as m, arc_at2.Model(d, components=["asr", "tags"]) as n:
        a, b = m.transcribe(x).utterances[0], n.transcribe(x).utterances[0]
        ta, tb = m.tag_text("call me back tomorrow at nine").utterances[0], n.tag_text("call me back tomorrow at nine").utterances[0]
    assert a.text == b.text
    diff = {k for k in a.heads if not np.array_equal(np.asarray(a.heads[k].p), np.asarray(b.heads[k].p))}
    assert diff == set(HEADS) & set(a.heads), diff
    assert all(np.array_equal(np.asarray(ta.heads[k].p), np.asarray(tb.heads[k].p)) for k in ta.heads)   # typed text: no branch
