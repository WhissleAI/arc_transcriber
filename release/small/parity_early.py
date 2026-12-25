#!/usr/bin/env python3
"""Raw-logit parity of the early-layer branches (1step Arc Full: ev_tap, head_pool), libarc's internals against PyTorch,
one lookahead per run:

  asr      H and E (the early layers) of arc_at2_asr_run against the NeMo stream (dump_at2_asr.py --early)
  stream   H, E of arc_at2_asr_stream fed 37 ms .. 1.1 s pieces of audio against arc_at2_asr_run
  tags     every head's logits of arc_at2_tags_run_early on the same H, E as the PyTorch TagLayer + EvTap + HeadPool
           (the training code), with words and audio only
  e2e      the same with libarc's own H, E against PyTorch's
  padding  frames past T_valid (T_valid < T) change nothing: the branch heads equal those of the clip cut at T_valid

    python release/small/parity_early.py --release DIR --tag tag.pt --code DIR --manifest M.jsonl --asr-ref DIR --att 70,13
--code: the training code (farfield.py, shealth.py, xheads.py, ev_tap.py, head_pool.py, model/). ARC_LIB: a shared libarc built with ONNX Runtime.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, ctypes as C, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FP, IP = C.POINTER(C.c_float), C.POINTER(C.c_int)


class Hyp(C.Structure):
    _fields_ = [("T", C.c_int), ("d_model", C.c_int), ("H", FP), ("n_early", C.c_int), ("E", FP), ("T_audio", C.c_int), ("duration", C.c_float)]


def tag_out_fields():
    """arc_at2_tag_out up to rows (the header's order); the rest is padding for its later fields"""
    return [("T", C.c_int), ("W", C.c_int), ("D", C.c_int), ("n_heads", C.c_int), ("trunk", FP),
            ("logits", C.POINTER(FP)), ("rows", IP), ("rest", C.c_char * 512)]


TagOut = type("TagOut", (C.Structure,), {"_fields_": tag_out_fields()})


class Head(C.Structure):
    _fields_ = [("name", C.c_char_p), ("kind", C.c_int), ("kind_name", C.c_char_p), ("n", C.c_int)]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--release", "--tag", "--code", "--manifest", "--asr-ref", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--att", default="70,13")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    sys.path[:0] = [HERE, a.code, os.path.join(a.code, "model"), os.path.join(HERE, "..", "..", "bindings", "python")]
    import farfield, shealth, xheads, ev_tap, head_pool
    from tag_model import TagLayer
    from parity_small import read_wav
    from arc_at2 import _lib as L
    import sentencepiece as spm
    farfield.enable(), shealth.enable(), xheads.enable()
    ck = torch.load(a.tag, map_location="cpu", weights_only=False, mmap=True)
    c = ck["tag_cfg"]
    tl = TagLayer(ck["head_dims"], c["n_tok"], d_enc=c["d_enc"], d=c["d"], n_layers=c["n_layers"], heads=c["heads"],
                  wc_layers=c["wc_layers"], ctx=c.get("ctx", False), s4=c.get("s4")).eval()
    tl.load_state_dict(ck["tag"], strict=True)
    q, p = ck["ev_tap_cfg"], ck["head_pool_cfg"]
    ev = ev_tap.EvTap(q["d_enc"], q["heads"], d=q["d"], k=q["k"], grad_scale=q["grad_scale"]).eval()
    ev.load_state_dict(ck["ev_tap"], strict=True)
    hpool = head_pool.HeadPool(p["d_enc"], p["heads"], d=p["d"], grad_scale=p["grad_scale"]).eval()
    hpool.load_state_dict(ck["head_pool"], strict=True)
    BR = list(q["heads"]) + list(p["heads"])
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.release, "tags", "tokenizer.model"))
    tj = {h["name"]: h for h in json.load(open(os.path.join(a.release, "tags", "tags.json")))["heads"]}
    from labels import HEADS

    lib = C.CDLL(os.environ["ARC_LIB"])
    V, S = C.c_void_p, C.c_char_p
    for n, r, ar in (("arc_at2_asr_create", V, [S, S, C.c_int, S, C.c_size_t]), ("arc_at2_asr_run", C.POINTER(Hyp), [V, FP, C.c_size_t]),
                     ("arc_at2_hyp_free", None, [V]), ("arc_at2_tags_load", V, [S]), ("arc_at2_tags_head", C.POINTER(Head), [V, C.c_int]),
                     ("arc_at2_tags_n_heads", C.c_int, [V]), ("arc_at2_tag_out_free", None, [V]), ("arc_pool_create", V, [C.c_int]),
                     ("arc_at2_tags_run_early", C.c_int, [V, V, FP, FP, C.c_int, C.c_int, IP, IP, C.c_int, C.c_int, C.POINTER(TagOut)]),
                     ("arc_at2_asr_stream_open", V, [V]), ("arc_at2_asr_stream_close", None, [V]), ("arc_at2_asr_stream_push", C.c_int, [V, FP, C.c_size_t]),
                     ("arc_at2_asr_stream_finish", C.c_int, [V]), ("arc_at2_asr_stream_frames", C.c_int, [V]),
                     ("arc_at2_asr_stream_H", FP, [V, C.c_int]), ("arc_at2_asr_stream_E", FP, [V, C.c_int])):
        f = getattr(lib, n)
        f.restype, f.argtypes = r, ar
    err = C.create_string_buffer(1024)
    asr = lib.arc_at2_asr_create(os.path.join(a.release, "asr").encode(), a.att.encode(), 4, err, 1024)
    assert asr, err.value
    tags = lib.arc_at2_tags_load(os.path.join(a.release, "tags").encode())
    pool = lib.arc_pool_create(4)
    names = [lib.arc_at2_tags_head(tags, i).contents.name.decode() for i in range(lib.arc_at2_tags_n_heads(tags))]
    arr = lambda ptr, *sh: np.ctypeslib.as_array(ptr, shape=sh).copy()
    fp = lambda x: x.ctypes.data_as(FP) if x is not None else None

    def c_logits(H, E, Tv, pcs, pw):
        o = TagOut()
        H, E = np.ascontiguousarray(H, np.float32), None if E is None else np.ascontiguousarray(E, np.float32)
        P, W = np.array(pcs + [0], np.int32), np.array(pw + [0], np.int32)
        assert not lib.arc_at2_tags_run_early(tags, pool, fp(H), fp(E), len(H), Tv, P.ctypes.data_as(IP), W.ctypes.data_as(IP), len(pcs), 0, C.byref(o))
        r = {n: arr(o.logits[i], o.rows[i], tj[n]["n"]) for i, n in enumerate(names) if o.rows[i]}
        lib.arc_at2_tag_out_free(C.byref(o))
        return r

    @torch.inference_mode()
    def t_logits(H, E, pcs, pw, early=True):
        T = len(H)
        enc, el = torch.from_numpy(H).float().T[None], torch.tensor([T])
        out = tl(enc=enc, enc_len=el, pieces=torch.tensor([pcs]), piece_word=torch.tensor([pw]), n_words=torch.tensor([pw[-1] + 1])) if pcs else tl(enc=enc, enc_len=el, B=1)
        lg = dict(tl.logits(out))
        if early:
            t = [x[None] for x in torch.from_numpy(E).float().split(c["d_enc"], -1)]
            for k, v in {**ev(t), **hpool(t, torch.ones(1, T, dtype=torch.bool))}.items():
                lg[k] = lg[k] + v
        r = {}
        for k, v in lg.items():
            if k not in tj:
                continue
            v = v[0].numpy().reshape(-1, v.shape[-1])
            if v.shape[1] != tj[k]["n"]:                 # labels the release does not ship
                voc = ck["vocab"].get(HEADS[k][1]) or []
                if not all(lb in voc for lb in tj[k]["labels"]):
                    continue
                v = v[:, [voc.index(lb) for lb in tj[k]["labels"]]]
            r[k] = v
        return r

    worst = {}

    def cmp(test, x, y, heads=None):
        for k in (heads or x):
            if k in x and k in y and len(x[k]):
                m = min(len(x[k]), len(y[k]))
                assert len(x[k]) == len(y[k]) or not m, (test, k, x[k].shape, y[k].shape)
                d = float(np.abs(x[k][:m] - y[k][:m]).max())
                w = worst.setdefault(test, {})
                w[k] = max(w.get(k, 0.0), d)

    D = c["d_enc"]
    rows, n_same, moved = [json.loads(l) for l in open(a.manifest)], 0, {k: 0.0 for k in BR}
    rng = np.random.default_rng(0)
    for r in rows:
        x = np.ascontiguousarray(read_wav(os.path.join(os.path.dirname(a.manifest), r["wav"])), np.float32)
        hy = lib.arc_at2_asr_run(asr, fp(x), len(x))
        T, Ta = hy.contents.T, hy.contents.T_audio
        H, E = arr(hy.contents.H, T, D), arr(hy.contents.E, T, 2 * D)
        lib.arc_at2_hyp_free(hy)
        z = np.load(os.path.join(a.asr_ref, r["uid"] + ".npz"))
        m = min(T, len(z["H"]))
        assert T == len(z["H"]) and len(z["E"]) == T, (r["uid"], T, z["H"].shape, z["E"].shape)
        cmp("asr", {"H": H[:m], "layer_2": E[:m, :D], "layer_5": E[:m, D:]}, {"H": z["H"][:m], "layer_2": z["E"][:m, :D], "layer_5": z["E"][:m, D:]})
        s = lib.arc_at2_asr_stream_open(asr)
        i = 0
        while i < len(x):
            n = int(rng.integers(600, 17600))
            y = np.ascontiguousarray(x[i:i + n])
            assert not lib.arc_at2_asr_stream_push(s, fp(y), len(y))
            i += n
        assert not lib.arc_at2_asr_stream_finish(s)
        Ts = lib.arc_at2_asr_stream_frames(s)
        assert Ts == T, (r["uid"], Ts, T)
        Hs, Es = arr(lib.arc_at2_asr_stream_H(s, 0), T, D), arr(lib.arc_at2_asr_stream_E(s, 0), T, 2 * D)
        lib.arc_at2_asr_stream_close(s)
        n_same += int(np.array_equal(Hs, H) and np.array_equal(Es, E))
        cmp("stream", {"H": Hs, "E": Es}, {"H": H, "E": E})
        ws = (r.get("ref") or "").split()[:60]
        pcs, pw = [], []
        for j, w in enumerate(ws):
            ids = sp.encode(w)
            pcs += ids
            pw += [j] * len(ids)
        zH, zE = z["H"][:Ta], z["E"][:Ta]
        for P, W in ((pcs, pw), ([], [])) if pcs else (([], []),):
            t = t_logits(zH, zE, P, W)
            t0 = t_logits(zH, zE, P, W, early=False)
            for k in BR:
                moved[k] = max(moved[k], float(np.abs(t[k] - t0[k]).max()))
            cmp("tags", c_logits(zH, zE, Ta, P, W), t)
            cmp("tags_no_early", c_logits(zH, None, Ta, P, W), t0)
            cmp("e2e", c_logits(H[:Ta], E[:Ta], Ta, P, W), t)
        if T > Ta:                                            # the tail pad's frames as padding
            f, g = c_logits(H, E, Ta, pcs, pw), c_logits(H[:Ta], E[:Ta], Ta, pcs, pw)
            cmp("padding", {k: f[k] if len(f[k]) == len(g[k]) else f[k][:Ta] for k in BR}, g, BR)
    s = dict(att=a.att, n=len(rows), T_max=max(len(np.load(os.path.join(a.asr_ref, r["uid"] + ".npz"))["H"]) for r in rows),
             stream_bit_identical=f"{n_same}/{len(rows)}", branch_adds_up_to={k: round(v, 2) for k, v in moved.items()})
    for t, w in worst.items():
        top = sorted(w.items(), key=lambda kv: -kv[1])[:3]
        s[t] = dict(worst=[(k, float(f"{v:.2e}")) for k, v in top], n_heads=len(w), branch_heads={k: float(f"{w[k]:.2e}") for k in BR if k in w})
    print(json.dumps(s, indent=1))
    json.dump(dict(summary=s, worst=worst), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
