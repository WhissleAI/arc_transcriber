"""arc_at2 against a real Arc Transcriber v2 bundle.

    ARC_AT2_MODEL=/path/to/at2-v2-int8 python -m pytest bindings/python/tests

ARC_AT2_MODEL may also be a registry name (resolved in ${ARC_MODEL_HOME:-~/.cache/arc}). Without it, only the checks
that need no weights run. The audio checks need libarc built with ONNX Runtime (make -C c shared ARC_ORT=...).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import arc_at2

REPO = Path(__file__).resolve().parents[3]
WAV = REPO / "examples" / "example_synth.wav"
MODEL = os.environ.get("ARC_AT2_MODEL")
need_model = pytest.mark.skipif(not MODEL, reason="set ARC_AT2_MODEL to a v2 bundle")
need_ort = pytest.mark.skipif(arc_at2.backend() == "none", reason="libarc built without ONNX Runtime")
TEXT = "remind me to call Jabari Smith at five thirty pm about the Lakers game"
NAMES = ["Jabari Smith", ("Los Angeles Lakers", "team", ["Lakers"])]


def test_library():
    assert arc_at2._lib.lib().arc_version_compare(arc_at2.libarc_version().encode(), arc_at2.MIN_LIBARC.encode()) >= 0


def test_errors_without_weights(tmp_path):
    with pytest.raises(arc_at2.ModelError):
        arc_at2.Model(str(tmp_path / "missing"))
    with pytest.raises(arc_at2.ArgumentError):
        arc_at2.Model(str(tmp_path), components=["linker"])
    with pytest.raises(arc_at2.ArgumentError):
        arc_at2.Model(str(tmp_path), components=["bogus"])
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"name": "t", "model_version": "9.0.0", "min_libarc": "99.0.0"}))
    with pytest.raises(arc_at2.VersionError) as e:
        arc_at2.Model(str(tmp_path))
    assert "99.0.0" in str(e.value) and e.value.code == 3
    with pytest.raises(arc_at2.ModelError):
        arc_at2.resolve_model("no-such-model-name")


def test_read_wav():
    x = arc_at2.read_wav(WAV)
    assert x.dtype == np.float32 and x.ndim == 1 and 20 * 16000 < x.size < 40 * 16000


@pytest.fixture(scope="module")
def model():
    m = arc_at2.Model(MODEL)
    m.set_names(NAMES)
    yield m
    m.close()


@need_model
def test_info_and_catalog(model):
    i = model.info
    assert {"tags", "linker"} <= set(i.components) and i.n_heads == len(model.catalog()) > 10
    cat = {h.name: h for h in model.catalog()}
    assert "ent" in cat and "intent2" in cat and all(h.labels for h in cat.values())
    json.dumps(i.to_dict())


@need_model
def test_tag_text(model):
    r = model.tag_text(TEXT)
    u = r.utterance
    assert u.text == TEXT and len(u.words) == len(TEXT.split())
    assert all(w.start is None for w in u.words)
    assert any(t.tag.startswith("entity.") for t in u.tags)
    assert any(t.tag == "entity.mention.person" and t.text == "Jabari Smith" for t in model.tag_text("call Jabari Smith").utterance.tags)
    assert u.intent is not None and u.intent.label.startswith("intent2.")
    assert "ent" in u.heads and u.heads["ent"].p.shape == (len(u.words), len(u.heads["ent"].labels))
    assert u.heads["intent2"].top(1)[0].label == u.intent.label
    linked = {n.entity for n in r.names if n.state == "linked"}
    assert "Los Angeles Lakers" in linked
    d = r.to_dict()
    json.dumps(d)
    assert isinstance(d["utterances"][0]["heads"]["ent"]["p"], list)


@need_model
def test_heads_subset(model):
    full = model.tag_text(TEXT).utterance
    with arc_at2.Model(MODEL, heads=["ent", "intent2"]) as m:
        cat = m.catalog()
        assert sum(h.enabled for h in cat) == 2 and sum(h.computed for h in cat) == 2
        u = m.tag_text(TEXT).utterance
        assert set(u.heads) == {"ent", "intent2"}
        assert u.act is None and u.intent.label == full.intent.label
        assert [t.to_dict() for t in u.tags] == [t.to_dict() for t in full.tags[:len(u.tags)]]
        with pytest.raises(arc_at2.ArgumentError):
            arc_at2.Model(MODEL, heads=["no_such_head"])


@need_model
def test_tags_only_and_blobs(model):
    ref = model.tag_text(TEXT)
    with arc_at2.Model(MODEL, components=["tags"]) as m:
        with pytest.raises(arc_at2.StateError):
            m.set_names(NAMES)
        assert m.tag_text(TEXT).names == []
    d = Path(arc_at2.resolve_model(MODEL))
    blobs = {p: (d / p).read_bytes() for p in ("tags/tags.json", "tags/tags.safetensors", "tags/tokenizer.model",
                                               "tags/linker.safetensors")}
    with arc_at2.Model(None, blobs=blobs) as m:
        assert m.info.dir is None
        m.set_names(NAMES)
        r = m.tag_text(TEXT)
        assert [t.to_dict() for t in r.utterance.tags] == [t.to_dict() for t in ref.utterance.tags]
        assert [n.to_dict() for n in r.names] == [n.to_dict() for n in ref.names]
    with arc_at2.Model(MODEL, load="read") as m:
        m.set_names(NAMES)
        assert [t.to_dict() for t in m.tag_text(TEXT).utterance.tags] == [t.to_dict() for t in ref.utterance.tags]


@need_model
def test_tag_words(model):
    r = model.tag_words([("call", 0.0, 0.3), ("Jabari", 0.3, 0.7), ("Smith", 0.7, 1.0)])
    u = r.utterance
    assert u.words[1].start == pytest.approx(0.3) and any(t.tag == "entity.mention.person" for t in u.tags)


@need_model
@need_ort
def test_transcribe_and_asr_only():
    x = arc_at2.read_wav(WAV)[: 8 * 16000]
    with arc_at2.Model(MODEL) as m:
        m.set_names(["Marcus Delaney", "Theo Brandt"])
        r = m.transcribe(x)
        u = r.utterance
        assert "Delaney" in u.text and u.words and u.words[0].start is not None
        assert any(n.entity == "Marcus Delaney" for n in r.names)
        assert "asr" in m.info.components
    with arc_at2.Model(MODEL, components=["asr"]) as m:
        r = m.transcribe(x)
        assert r.utterance.words and not r.utterance.tags and not r.utterance.heads
        with pytest.raises(arc_at2.StateError):
            m.tag_text("hello")


@need_model
@need_ort
def test_stream():
    x = arc_at2.read_wav(WAV)[: 12 * 16000]
    seen = []
    with arc_at2.Model(MODEL, components=["asr", "tags", "linker"]) as m:
        m.set_names(["Marcus Delaney", "Theo Brandt"])
        with m.stream(lookahead="70,6", on_event=seen.append) as s:
            with pytest.raises(arc_at2.StateError):
                m.stream()
            with pytest.raises(arc_at2.StateError):
                m.transcribe(x[:16000])
            events = list(s.feed(x[i:i + 3200] for i in range(0, x.size, 3200)))
            with pytest.raises(arc_at2.StateError):
                s.finish()
            cs, au = s.stats()
        assert events == seen
        kinds = {e.kind for e in events}
        assert {"partial", "final"} <= kinds
        finals = [e for e in events if e.kind == "final"]
        assert finals and all(e.result is not None for e in finals)
        text = " ".join(e.text for e in finals)
        assert "Delaney" in text
        assert au > 11 and cs > 0
        with m.stream() as s2:   # reopens after close
            s2.finish()


@need_model
@need_ort
def test_hindi():
    d = Path(arc_at2.resolve_model(MODEL))
    if not (d / "hindi" / "hindi_config.json").exists():
        pytest.skip("no hindi/ in the bundle")
    with arc_at2.Model(MODEL, components=["tags", "hindi"], hindi_beam=1) as m:
        r = m.tag_text("I will call you at five")
        assert r.utterance.hindi and any("ऀ" <= ch <= "ॿ" for ch in r.utterance.hindi)
        assert m.info.hindi_int8 is not None


@need_model
@pytest.mark.skipif(arc_at2.backend() != "none", reason="needs a libarc without ONNX Runtime")
def test_no_ort_says_so():
    with pytest.raises(arc_at2.UnsupportedError) as e:
        arc_at2.Model(MODEL, components=["asr"])
    assert "ONNX Runtime" in str(e.value)
    with arc_at2.Model(MODEL) as m:
        with pytest.raises(arc_at2.UnsupportedError):
            m.transcribe(np.zeros(16000, np.float32))
