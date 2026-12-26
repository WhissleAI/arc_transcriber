"""A names linker file with values that are not numbers: refused with a clear message, never a read outside memory or a link.
    ARC_LIB=c/build/libarc.dylib ARC_AT2_MODEL=DIR python -m pytest bindings/python/tests/test_damaged_linker.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import arc_at2

MODEL = os.environ.get("ARC_AT2_MODEL")
if not MODEL:
    pytest.skip("set ARC_AT2_MODEL to a v2 bundle", allow_module_level=True)
SRC = Path(arc_at2.resolve_model(MODEL))
if not (SRC / "tags" / "linker.safetensors").exists():
    pytest.skip("the bundle ships no names linker (1step Arc Mini)", allow_module_level=True)
NAMES = ["Jabari Smith", "Karen Miller", "Acme Health"]
TEXTS = ["please call Jabari Smith today", "I spoke with Karen Miller at Acme Health", "Bob Johnson from Microsoft met Angela Merkel in Berlin"]


def damaged(tmp, tensor, value, share=1.0):
    """the bundle by links, with `value` written over a share of one tensor's rows"""
    (tmp / "tags").mkdir()
    for d, o in ((SRC, tmp), (SRC / "tags", tmp / "tags")):
        for f in d.iterdir():
            if f.name not in ("tags", "linker.safetensors"):
                (o / f.name).symlink_to(f.resolve())
    b = bytearray((SRC / "tags" / "linker.safetensors").read_bytes())
    n = int.from_bytes(b[:8], "little")
    t = json.loads(b[8:8 + n])[tensor]
    dt = {"F16": np.float16, "F32": np.float32}[t["dtype"]]
    a = np.frombuffer(b, dt, offset=8 + n + t["data_offsets"][0], count=int(np.prod(t["shape"]))).reshape(t["shape"])
    a[np.random.default_rng(1).random(a.shape[0]) <= share] = value
    (tmp / "tags" / "linker.safetensors").write_bytes(b)
    return tmp


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("tensor", ["log_tau", "rr.0.bias", "names.mlp.1.weight"])
def test_refused_at_opening(tmp_path, tensor, value):
    with pytest.raises(arc_at2.ModelError, match=tensor):
        arc_at2.Model(damaged(tmp_path, tensor, value), components=["tags", "linker"], threads=1)


@pytest.mark.parametrize("share", [1.0, 0.02, 0.002])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_name_table(tmp_path, value, share):
    with arc_at2.Model(damaged(tmp_path, "names.bag.weight", value, share), components=["tags", "linker"], threads=1) as m:
        before = [m.tag_text(t).text for t in TEXTS]
        try:
            m.set_names(NAMES)
        except arc_at2.ModelError as e:
            assert "damaged" in str(e)
        else:
            assert share < 1   # the damage missed the list's own rows; the heard names may still hit it
        assert [m.tag_text(t).text for t in TEXTS] == before
