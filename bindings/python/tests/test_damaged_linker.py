"""A names linker file with values that are not numbers: refused with a clear message, never a read outside memory or a link.
    ARC_LIB=c/build/libarc.dylib ARC_AT2_MODEL=DIR python -m pytest bindings/python/tests/test_damaged_linker.py
"""
import json
import os
import shutil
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


@pytest.fixture
def folder(tmp_path):
    """removed after each case, pass or fail: a damaged linker takes up to 103 MB (everything else is links)"""
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)


FILES = ["linker.safetensors", "linker_q4.safetensors"]


def read(b):
    n = int.from_bytes(b[:8], "little")
    h = json.loads(b[8:8 + n])
    meta = h.pop("__metadata__", {})
    dt = {"F16": np.float16, "F32": np.float32, "I8": np.int8, "U8": np.uint8}
    return {k: np.frombuffer(b, dt[v["dtype"]], offset=8 + n + v["data_offsets"][0], count=int(np.prod(v["shape"]))).reshape(v["shape"]).copy()
            for k, v in h.items()}, meta


def write(path, t, meta):
    h, p, dt = {"__metadata__": meta} if meta else {}, 0, {np.float16: "F16", np.float32: "F32", np.int8: "I8", np.uint8: "U8"}
    t = dict(sorted(t.items(), key=lambda kv: -kv[1].itemsize))   # wide values first: aligned
    for k, a in t.items():
        h[k] = {"dtype": dt[a.dtype.type], "shape": list(a.shape), "data_offsets": [p, p + a.nbytes]}
        p += a.nbytes
    j = json.dumps(h).encode()
    j += b" " * (-len(j) % 8)
    with open(path, "wb") as f:
        f.write(len(j).to_bytes(8, "little") + j)
        for a in t.values():
            f.write(a.tobytes())


def to_q4(t):
    """the 4-bit name table: two values a byte (low first, minus 8) and a scale per row"""
    x = t["names.bag.weight"].astype(np.float32)
    s = np.abs(x).max(1) / 7
    s[s == 0] = 1
    q = (np.clip(np.round(x / s[:, None]), -7, 7) + 8).astype(np.uint8)
    return dict(t, **{"names.bag.weight": q[:, ::2] | q[:, 1::2] << 4, "names.bag.scale": s})


def damaged(tmp, tensor, value, share=1.0, file="linker.safetensors"):
    """the bundle by links, with `value` written over a share of one tensor's rows (tensor None: a sound file)"""
    (tmp / "tags").mkdir()
    for d, o in ((SRC, tmp), (SRC / "tags", tmp / "tags")):
        for f in d.iterdir():
            if f.name not in ("tags", *FILES):
                (o / f.name).symlink_to(f.resolve())
    t, meta = read((SRC / "tags" / "linker.safetensors").read_bytes())
    if "q4" in file:
        t = to_q4(t)
    if tensor:
        a = t[tensor]
        a[np.random.default_rng(1).random(a.shape[0]) <= share] = value
    write(tmp / "tags" / file, t, meta)
    return tmp


@pytest.mark.parametrize("file", FILES)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("tensor", ["log_tau", "rr.0.bias", "names.mlp.1.weight"])
def test_refused_at_opening(folder, tensor, value, file):
    with pytest.raises(arc_at2.ModelError, match=tensor):
        arc_at2.Model(damaged(folder, tensor, value, file=file), components=["tags", "linker"], threads=1)


@pytest.mark.parametrize("share", [1.0, 0.002])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_q4_scale_refused_at_opening(folder, value, share):
    with pytest.raises(arc_at2.ModelError, match="names.bag.scale"):
        arc_at2.Model(damaged(folder, "names.bag.scale", value, share, FILES[1]), components=["tags", "linker"], threads=1)


@pytest.mark.parametrize("file", FILES)
def test_default_components_open_without_it(folder, file):
    """not asked for by name: the model works as if the file were absent, and setting a list says why"""
    with arc_at2.Model(damaged(folder, "rr.0.bias", float("nan"), file=file), threads=1) as m:
        assert all(m.tag_text(t).text for t in TEXTS)
        with pytest.raises(Exception, match="download the file again"):
            m.set_names(NAMES)


def test_q4_links(folder):
    with arc_at2.Model(damaged(folder, None, 0, file=FILES[1]), components=["tags", "linker"], threads=1) as m:
        m.set_names(NAMES)
        m.set_names_search(True)
        assert [n.entity for t in TEXTS for n in m.tag_text(t).names if n.state == "linked"] == NAMES


@pytest.mark.parametrize("share", [1.0, 0.02, 0.002])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_name_table(folder, value, share):
    with arc_at2.Model(damaged(folder, "names.bag.weight", value, share), components=["tags", "linker"], threads=1) as m:
        before = [m.tag_text(t).text for t in TEXTS]
        try:
            m.set_names(NAMES)
        except arc_at2.ModelError as e:
            assert "damaged" in str(e)
        else:
            assert share < 1   # the damage missed the list's own rows; the heard names may still hit it
        assert [m.tag_text(t).text for t in TEXTS] == before
