"""python3 linker_files.py PROGRAM PACKAGE LINKER.safetensors [WORK_FOLDER]
A missing, damaged or odd names linker must never crash or stop the model: it opens as if the file were absent, and setting
a list says why. PROGRAM = linker_files.c built with -fsanitize=address,undefined. PACKAGE: a folder with tags/ (its own
linker file, if any, is not used)."""
import json, os, random, shutil, struct, subprocess, sys, tempfile
prog, pkg, good = map(os.path.abspath, sys.argv[1:4])
B = open(good, "rb").read(); n = struct.unpack("<Q", B[:8])[0]; h = json.loads(B[8:8 + n]); body = B[8 + n:]
T = tempfile.mkdtemp(dir=sys.argv[4] if len(sys.argv) > 4 else None)
os.makedirs(T + "/tags")
for d in ("", "/tags"):
    for f in os.listdir(pkg + d):
        if f not in ("tags", "linker.safetensors", "linker_q4.safetensors"): os.symlink(f"{pkg}{d}/{f}", f"{T}{d}/{f}")
L = T + "/tags/" + ("linker_q4" if h["names.bag.weight"]["dtype"] == "U8" else "linker") + ".safetensors"
def mk(hd, b=body):
    j = json.dumps(hd).encode(); j += b" " * (-len(j) % 8); return struct.pack("<Q", len(j)) + j + b
def ed(f): x = json.loads(json.dumps(h)); f(x); return mk(x)
def meta(**kw): return ed(lambda x: x.setdefault("__metadata__", {}).update(kw))
def fill(name, v, part=1.0):
    a, z = h[name]["data_offsets"]; dt = h[name]["dtype"]; z = a + int((z - a) * part) // 4 * 4
    return B[:8 + n + a] + {"F32": struct.pack("<f", v), "F16": struct.pack("<e", v) * 2}[dt] * ((z - a) // 4) + B[8 + n + z:]
k = "names.bag.weight"; r = random.Random(1); flip = bytearray(B)
for _ in range(200): flip[r.randrange(8 + n, len(B))] ^= 0xFF
quant = h[k]["dtype"] in ("I8", "U8"); nan = float("nan")
GONE, OK, EITHER = "gone", "ok", "either"
C = {"no file": (None, GONE), "good file": (B, OK), "empty file": (b"", GONE), "cut in half": (B[:len(B) // 2], GONE), "last 100 bytes missing": (B[:-100], GONE),
     "random bytes": (r.randbytes(5000), GONE), "header length huge": (struct.pack("<Q", 2**62) + B[8:4000], GONE), "header not json": (B[:8] + b"x" * n + body, GONE),
     "offset outside file": (ed(lambda x: x[k].update(data_offsets=[10**12, 10**12 + 4])), GONE), "one tensor missing": (ed(lambda x: x.pop(k)), GONE),
     "wrong shape": (ed(lambda x: x[k].update(shape=[3, 3])), GONE), "200 bytes flipped": (bytes(flip), EITHER),
     "a small table is no number": (fill("rr.4.weight", nan), GONE), "a matrix is no number": (fill("rr.0.weight", nan), EITHER),
     "the scale is no number" if quant else "the name table is no number": (fill("names.bag.scale" if quant else k, nan), GONE if quant else EITHER),
     "names_rule not json": (meta(names_rule="{oops", names_search="1"), OK),
     "names_rule silly values": (meta(names_rule='{"s50":1e99,"slope":-5,"s_min":2,"s_max":-1,"short_n":1e30,"max_n":-1e30,"lead":null}', names_search="1"), OK),
     "search by default": (meta(names_search="1"), OK)}
if quant: C["no scale"] = (ed(lambda x: x.pop("names.bag.scale")), GONE)
bad = 0; plain = None
def run(comp):
    p = subprocess.run([prog, T, str(comp)], capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout.strip().split("\n"), [l for l in p.stderr.splitlines() if "ERROR" in l or "runtime error" in l]
try:
    for nm, (b, want) in C.items():
        if os.path.exists(L): os.remove(L)
        if b is not None: open(L, "wb").write(b)
        rc, o, san = run(0); why = []
        if rc or san: why.append(f"exit {rc} {san[:2]}")
        if not o[0].startswith("open ok"): why.append("did not open")
        else:
            set_ok = "set_names 0" in o[0]
            if want == GONE and (set_ok or not ("optional download" in o[0] if b is None else "could not be read" in o[0] and "download the file again" in o[0])): why.append("no clear reason")
            if want == OK and not set_ok: why.append("list refused")
            if nm == "no file": plain = o[1:]
            if want == GONE and o[1:] != plain: why.append("not as without the file")
            if want == OK and not all("linked=Pantosec" in o[i] for i in (2,)): why.append("search does not find the medicine")
            if "is no number" in nm and any("linked=" in l and l.startswith("search") for l in o): why.append("linked from damaged weights")
        rc2, o2, san2 = run(6)
        if rc2 or san2: why.append(f"by name: exit {rc2} {san2[:2]}")
        if want == GONE and not o2[0].startswith("open FAILED"): why.append("asked for by name, but opened")
        bad += bool(why); print(("FAILED " if why else "ok     ") + nm, why or "", "|", o[0][:260], "|", " ; ".join(o[1:]))
finally: shutil.rmtree(T, ignore_errors=True)
print(f"{bad} FAILED" if bad else f"linker_files ok, {len(C)} cases, table {h[k]['dtype']}"); sys.exit(bool(bad))
