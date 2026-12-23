#!/usr/bin/env python3
"""C-API parity of a 1step Arc Full / Mini release folder against the PyTorch reference, on a dev manifest.

C side: libarc through the Python binding's library (arc_at2_open + arc_at2_transcribe; Mini greedy, one utterance), the
shipped files exactly. PyTorch side: the training code's modules on the checkpoint split (split_ckpt.py output).

  Mini: python release/small/parity_small.py --backbone mini --release REL --split SPLIT --code V6CODE \\
            --manifest dev200/manifest.jsonl --out parity_mini.json
        PyTorch = MiniAEDBackbone (fp32 Moonshine rebuilt from SPLIT/arc_mini_asr.pt) encode + greedy (cap ceil(s x 8) + 6),
        TagLayer on its pooled 80 ms frames.
  Full: python release/small/parity_small.py --backbone full --release REL --split SPLIT --code V6CODE \\
            --asr-ref REF_DIR --manifest dev200/manifest.jsonl --out parity_full.json
        REF_DIR = c/tools/dump_at2_asr.py --nemo SPLIT/arc_full_asr.nemo --att 70,13 (NeMo cache-aware streaming, greedy RNNT):
        its text, and its streamed encoder output H for the TagLayer. A checkpoint with early-layer branches
        (ev_tap, head_pool) also needs dump_at2_asr.py --early 2 5; the branches are the training code's own modules
        (ev_tap.py EvTap, head_pool.py HeadPool), added to the logits as their attach() does.

The TagLayer always reads the C side's words (so head differences measure the tag layer and its input frames, not word
differences) at vertical = generic, no context. Reported per model: words identical (after normalisation), WER of C vs
PyTorch and of each vs the reference text, max |p_C - p_torch| per head over all clips (probabilities; reg heads in their
units), argmax agreement of every utterance-level cls head (intent2, act, emo ...), word-tag agreement (argmax per word of
word heads), C latency p50 / p95 per clip (ms, Mac CPU, threads as given).
--code: the training code (tag_model.py, labels.py, s4.py, losses.py in model/; backbones.py, farfield.py, shealth.py,
xheads.py next to it). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE."""
import argparse, ctypes as C, json, os, re, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "bindings", "python"))


def norm(t):
    t = (t or "").lower().replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return t.split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def read_wav(p):
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == 16000, (p, sr)
    return x


def torch_probs(kind, z, zm=None, zs=None):
    import torch
    if kind in ("word", "cls", "soft"):
        return torch.softmax(z, -1).numpy()
    if kind == "reg":
        return (z.double().numpy() * zs + zm).astype(np.float32)
    if kind == "sec":
        T = z.shape[0]
        S = max(1, int(np.ceil(T * 0.08)))
        out = np.zeros((S, z.shape[1]), np.float64)
        cnt = np.zeros(S)
        for r in range(T):
            s = min(int(np.floor(r * 0.08)), S - 1)
            out[s] += z[r].double().numpy()
            cnt[s] += 1
        return (1 / (1 + np.exp(-out / np.maximum(cnt, 1)[:, None]))).astype(np.float32)
    return torch.sigmoid(z).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=("mini", "full"), required=True)
    for k in ("--release", "--split", "--code", "--manifest", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--asr-ref", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    sys.path[:0] = [a.code, os.path.join(a.code, "model")]
    import farfield as FF, shealth as SH, xheads as XH
    from tag_model import TagLayer
    from arc_at2 import _lib as L
    import sentencepiece as spm
    FF.enable(); SH.enable(); XH.enable()
    tagpt = os.path.join(a.split, "arc_mini_aed_tag.pt" if a.backbone == "mini" else "arc_full_tag.pt")
    ck = torch.load(tagpt, map_location="cpu", weights_only=False, mmap=True)
    c = ck["tag_cfg"]
    tl = TagLayer(ck["head_dims"], c["n_tok"], d_enc=c["d_enc"], d=c["d"], n_layers=c["n_layers"], heads=c["heads"],
                  wc_layers=c["wc_layers"], ctx=c.get("ctx", False), s4=c.get("s4"))
    miss, unexp = tl.load_state_dict(ck["tag"], strict=False)
    assert not miss and not unexp, (miss[:4], unexp[:4])
    tl.eval()
    ev = hpool = None
    if ck.get("ev_tap"):
        import ev_tap as EVT
        q = ck["ev_tap_cfg"]
        ev = EVT.EvTap(q["d_enc"], q["heads"], d=q["d"], k=q["k"], grad_scale=q["grad_scale"]).eval()
        ev.load_state_dict(ck["ev_tap"], strict=True)
    if ck.get("head_pool"):
        import head_pool as HPL
        q = ck["head_pool_cfg"]
        hpool = HPL.HeadPool(q["d_enc"], q["heads"], d=q["d"], grad_scale=q["grad_scale"]).eval()
        hpool.load_state_dict(ck["head_pool"], strict=True)
    early = {h: 0.0 for m_ in (ev, hpool) if m_ for h in m_.out}
    tj = json.load(open(os.path.join(a.release, "tags", "tags.json")))
    kinds = {h["name"]: h["kind"] for h in tj["heads"]}
    labs = {h["name"]: h.get("labels") or [] for h in tj["heads"]}
    from labels import HEADS
    zst = {}
    for h_ in tj["heads"]:
        zs_ = np.array(h_.get("zstats") or [[0.0, 1.0]] * h_["n"], np.float64)   # [n][mean, sd]
        zst[h_["name"]] = (zs_[:, 0], zs_[:, 1])
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.release, "tags", "tokenizer.model"))

    bb = None
    ref = {}
    if a.backbone == "mini":
        import tempfile, types
        sys.path.insert(0, HERE)
        import build_small_release as BSR
        import backbones as BB
        import atexit, shutil
        td = tempfile.mkdtemp(prefix="moon32_", dir=os.environ.get("TMPDIR"))
        atexit.register(shutil.rmtree, td, True)
        BSR.mini_moon(types.SimpleNamespace(split=a.split, moon_dtype="f32", tag="parity",
                                            template=os.path.join(HERE, "mini_template")), td)
        bb = BB.MiniAEDBackbone(os.path.join(td, "asr", "moonshine"), None, log=lambda *x: None).eval()
    else:
        for l in open(os.path.join(a.asr_ref, "asr_ref.jsonl")):
            r = json.loads(l)
            ref[r["uid"]] = r

    lib = L.lib()
    cfg = L.arc_at2_config()
    lib.arc_at2_config_default(C.byref(cfg))
    cfg.threads = a.threads
    cfg.components = L.ASR | L.TAGS
    err = C.create_string_buffer(1024)
    h = lib.arc_at2_open(a.release.encode(), C.byref(cfg), err, len(err))
    assert h, err.value

    rows = [json.loads(l) for l in open(a.manifest) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    mdir = os.path.dirname(os.path.abspath(a.manifest))
    hd_max, cls_same, cls_n, wt_same, wt_n = {}, {}, {}, 0, 0
    res, lat, same, e_ct, n_t, e_cr, e_tr, n_r = [], [], 0, 0, 0, 0, 0, 0
    for r in rows:
        x = read_wav(os.path.join(mdir, r["wav"]))
        if a.backbone == "mini":
            n = max(len(x), 3200)
            w = np.zeros(n, np.float32)
            w[:len(x)] = x
            x = w[: n // 80 * 80]
        o = L.arc_options(names=0, events=0, trunk=1)
        if hasattr(o, "beams"):
            o.beams = 1
            o.one_utterance = 1
        t0 = time.perf_counter()
        rp = lib.arc_at2_transcribe(h, x.ctypes.data_as(L.c_float_p), x.size, C.byref(o))
        lat.append(1000 * (time.perf_counter() - t0))
        assert rp, lib.arc_last_error()
        R = rp.contents
        cw = []
        for u in range(R.n_utts):
            U = R.utts[u]
            cw += [U.words[i].text.decode() for i in range(U.n_words)]
        heads_c = {}
        for u in range(min(1, R.n_utts)):
            hp = C.POINTER(L.arc_head)()
            nh = lib.arc_utt_heads(rp, u, C.byref(hp))
            for k in range(nh):
                hh = hp[k]
                if hh.rows and hh.n:
                    heads_c[hh.head.decode()] = np.ctypeslib.as_array(hh.p, shape=(hh.rows * hh.n,)).reshape(hh.rows, hh.n).copy()
        lib.arc_result_free(rp)
        ctext = " ".join(cw)
        # PyTorch transcript + encoder frames for the tag layer
        with torch.no_grad():
            if a.backbone == "mini":
                enc, el = bb.encode(torch.from_numpy(x)[None], torch.tensor([len(x)]))
                ttext = bb.greedy_rows([0])[0]
            else:
                rr = ref[r["uid"]]
                ttext = rr["text"]
                z = np.load(os.path.join(a.asr_ref, r["uid"] + ".npz"))
                H = torch.from_numpy(z["H"]).float()
                Tc = next((v.shape[0] for k_, v in heads_c.items() if kinds.get(k_) in ("frame", "fbin")), H.shape[0])
                H = H[:Tc]
                enc, el = H.T[None], torch.tensor([H.shape[0]])
            pcs, pw = [], []
            for i, t_ in enumerate(cw):
                ids = sp.encode(t_)
                pcs += ids
                pw += [i] * len(ids)
            if cw:
                out = tl(enc=enc, enc_len=el, pieces=torch.tensor([pcs]), piece_word=torch.tensor([pw]),
                         n_words=torch.tensor([len(cw)]))
            else:
                out = tl(enc=enc, enc_len=el, B=1)
            lg = tl.logits(out)
            if (ev or hpool) and enc.shape[-1]:
                tp_ = [t_[None] for t_ in torch.from_numpy(z["E"][:Tc]).float().split(c["d_enc"], -1)]
                add = {}
                if ev:
                    add.update(ev(tp_))
                if hpool:
                    add.update(hpool(tp_, torch.ones(1, Tc, dtype=torch.bool)))
                for k_, v_ in add.items():
                    lg[k_] = lg[k_] + v_
                    early[k_] = max(early[k_], float(v_.abs().max()))
        a_, b_, rf = norm(ctext), norm(ttext), norm(r.get("ref", ""))
        same += int(a_ == b_)
        e_ct += edits(b_, a_)
        n_t += len(b_)
        e_cr += edits(rf, a_)
        e_tr += edits(rf, b_)
        n_r += len(rf)
        row_d = {}
        for k, pc in heads_c.items():
            if k not in lg:
                continue
            kd = kinds[k]
            zt = lg[k][0]
            if zt.shape[-1] != pc.shape[1]:   # the export dropped labels (NOT_YET): keep the logits of the shipped labels
                vk = HEADS[k][1]
                voc = ck["vocab"][vk] if isinstance(vk, str) else []
                keep = [voc.index(lb) for lb in labs[k]] if voc and all(lb in voc for lb in labs[k]) else None
                if keep is None or len(keep) != pc.shape[1]:
                    continue
                zt = zt[..., keep]
            pt = torch_probs(kd, zt, *zst[k]) if kd == "reg" else torch_probs(kd, zt)
            pt = pt.reshape(-1, pc.shape[1]) if pt.ndim == 1 else pt
            if kd == "reg":
                pt = pt.reshape(1, -1)
            m = min(pt.shape[0], pc.shape[0])
            if m == 0:
                continue
            d = float(np.abs(pc[:m] - pt[:m]).max())
            row_d[k] = d
            hd_max[k] = max(hd_max.get(k, 0.0), d)
            if kd in ("cls", "soft") and pc.shape[0] == 1:
                cls_n[k] = cls_n.get(k, 0) + 1
                cls_same[k] = cls_same.get(k, 0) + int(int(pc[0].argmax()) == int(pt[0].argmax()))
            if kd == "word":
                ac, at_ = pc[:m].argmax(1), pt[:m].argmax(1)
                wt_same += int((ac == at_).sum())
                wt_n += m
        res.append(dict(uid=r["uid"], src=r.get("src"), dur=round(len(x) / 16000, 2), ms=round(lat[-1], 1), c=ctext, torch=ttext,
                        same=a_ == b_, head_max=max(row_d.values()) if row_d else 0.0))
        print(f"{'=' if a_ == b_ else 'X'} {r['uid']} {lat[-1]:.0f} ms head {res[-1]['head_max']:.1e}", flush=True)
    lib.arc_at2_destroy(h)
    worst = sorted(hd_max.items(), key=lambda kv: -kv[1])
    s = dict(backbone=a.backbone, release=a.release, n=len(res), words_identical=same,
             wer_c_vs_torch=round(e_ct / max(1, n_t), 4), wer_c_vs_ref=round(e_cr / max(1, n_r), 4),
             wer_torch_vs_ref=round(e_tr / max(1, n_r), 4),
             early_branch_max_logit={k: round(v, 3) for k, v in early.items()} or None,
             head_max_abs=round(worst[0][1], 5) if worst else None, head_max_abs_by_head={k: round(v, 5) for k, v in worst},
             cls_argmax_agree={k: f"{cls_same[k]}/{cls_n[k]}" for k in sorted(cls_n)},
             word_tag_argmax_agree=f"{wt_same}/{wt_n}",
             c_ms_p50=round(float(np.percentile(lat, 50)), 1), c_ms_p95=round(float(np.percentile(lat, 95)), 1),
             audio_s=round(sum(x_["dur"] for x_ in res), 1), c_rtfx=round(sum(x_["dur"] for x_ in res) / (sum(lat) / 1000), 1),
             threads=a.threads)
    print(json.dumps({k: v for k, v in s.items() if k != "head_max_abs_by_head"}))
    json.dump(dict(summary=s, rows=res), open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
