"""A model folder made of symbolic links to files with other names, as the Hugging Face cache keeps them. ONNX Runtime 1.24 and later
refuse weights behind such a link, so libarc gives it the real place. Same results as the plain folder.
    ARC_LIB=c/build/nft2/libarc.dylib ARC_AT2_MODEL=DIR python -m pytest bindings/python/tests/test_linked_folder.py
"""
import os
from pathlib import Path

import numpy as np
import pytest

import arc_at2

MODEL = os.environ.get("ARC_AT2_MODEL")
WAV = Path(__file__).resolve().parents[3] / "examples" / "example_synth.wav"


@pytest.mark.skipif(not MODEL, reason="set ARC_AT2_MODEL to a v2 bundle")
def test_linked_folder(tmp_path):
    src = Path(arc_at2.resolve_model(MODEL)).resolve()
    if arc_at2.backend() == "none" and not (src / "asr" / "moonshine").exists():
        pytest.skip("libarc built without ONNX Runtime")
    blobs, snap = tmp_path / "blobs", tmp_path / "snapshots" / "model"
    blobs.mkdir()
    files = [p for d in (".", "asr", "asr/moonshine", "tags") if (src / d).is_dir() for p in sorted((src / d).iterdir()) if p.is_file()]
    for i, p in enumerate(files):
        real, link = blobs / f"{i:064x}", snap / p.relative_to(src)
        try:
            os.link(p.resolve(), real)
        except OSError:
            pytest.skip("the model is on another disk")   # a copy would take gigabytes
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(real, link.parent))
    x = arc_at2.read_wav(str(WAV))[: 16000 * 6]
    out = []
    for d in (src, snap):
        with arc_at2.Model(d, components=["asr", "tags"], threads=2) as m:
            u = m.transcribe(x).utterances[0]
            out.append((u.text, [(w.text, w.start, w.end, w.tag) for w in u.words], {h: np.asarray(v.p).tobytes() for h, v in u.heads.items()}))
    assert out[0][0] and out[0] == out[1]
