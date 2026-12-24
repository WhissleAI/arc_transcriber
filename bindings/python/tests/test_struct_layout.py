"""The binding's ctypes structs against c/include/arc.h as the C compiler lays them out: sizes, every field's offset and
size, and no field missing. A struct that is short of the header is silent otherwise: libarc reads past the end of the
caller's memory (arc_at2_stream_config up to 1.8.0: the live display settings were whatever lay behind it).

Needs a C compiler ($CC, default cc) and the checkout's arc.h; no libarc, no weights, no numpy.
    python -m pytest bindings/python/tests/test_struct_layout.py      or      python bindings/python/tests/test_struct_layout.py
"""
import ctypes as C
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HEADER = REPO / "c" / "include" / "arc.h"


def binding():
    """_lib.py alone (the package needs numpy; the declarations do not)"""
    sp = importlib.util.spec_from_file_location("arc_at2_lib_layout", REPO / "bindings" / "python" / "arc_at2" / "_lib.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def structs(m):
    return {k: v for k, v in vars(m).items() if isinstance(v, type) and issubclass(v, C.Structure) and v is not C.Structure}


def header_fields(name):
    """the field names of `typedef struct [tag] { ... } name;` in order"""
    src = re.sub(r"/\*.*?\*/", " ", HEADER.read_text(encoding="utf-8"), flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)
    body = re.search(r"struct\s*\w*\s*\{([^{}]*)\}\s*" + re.escape(name) + r"\s*;", src)
    assert body, f"{name}: no such struct in arc.h"
    out = []
    for decl in body.group(1).split(";"):
        decl = " ".join(decl.split())
        if not decl:
            continue
        fn = re.search(r"\(\s*\*\s*(\w+)\s*\)", decl)   # a function pointer
        if fn:
            out.append(fn.group(1))
        else:
            out += [re.search(r"(\w+)\s*(?:\[[^\]]*\])?\s*$", part).group(1) for part in decl.split(",")]
    return out


def compiler():
    cc = shlex.split(os.environ.get("CC") or "cc")
    return cc if cc and shutil.which(cc[0]) else None


def c_layout(names):
    """{struct: (size, {field: (offset, size)})} from the compiler, over the header's own field lists"""
    lines = ["#include <stddef.h>", "#include <stdio.h>", '#include "arc.h"', "int main(void) {"]
    for n in names:
        lines.append(f'  printf("{n} . %zu 0\\n", sizeof({n}));')
        lines += [f'  printf("{n} {f} %zu %zu\\n", offsetof({n}, {f}), sizeof((({n}*)0)->{f}));' for f in header_fields(n)]
    lines += ["  return 0;", "}"]
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "layout.c", Path(d) / "layout"
        src.write_text("\n".join(lines) + "\n")
        subprocess.run(compiler() + ["-std=c11", "-I", str(HEADER.parent), "-o", str(exe), str(src)], check=True)
        txt = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    out = {n: [0, {}] for n in names}
    for n, f, a, b in (ln.split() for ln in txt.splitlines()):
        if f == ".":
            out[n][0] = int(a)
        else:
            out[n][1][f] = (int(a), int(b))
    return out


def problems():
    py = structs(binding())
    assert "arc_at2_stream_config" in py and "arc_at2_config" in py
    bad = []
    for n, (size, fields) in c_layout(sorted(py)).items():
        t = py[n]
        mine = {f[0]: (getattr(t, f[0]).offset, getattr(t, f[0]).size) for f in t._fields_}
        missing = [f for f in fields if f not in mine]
        if missing:
            bad.append(f"{n}: missing from the binding: {', '.join(missing)}")
        bad += [f"{n}.{f}: not in arc.h" for f in mine if f not in fields]
        bad += [f"{n}.{f}: offset, size {mine[f]} here, {fields[f]} in arc.h" for f in mine if f in fields and mine[f] != fields[f]]
        if C.sizeof(t) != size:
            bad.append(f"{n}: {C.sizeof(t)} bytes in the binding, {size} in arc.h")
    return bad


def test_struct_layouts_match_the_header():
    if not compiler():
        import pytest
        pytest.skip("no C compiler (set CC)")
    bad = problems()
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    if not compiler():
        print("SKIP test_struct_layout: no C compiler (set CC)")
        sys.exit(0)
    b = problems()
    print("\n".join(b) if b else f"PASS test_struct_layout: {len(structs(binding()))} structs match arc.h")
    sys.exit(1 if b else 0)
