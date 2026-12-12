"""Per-item logit dumps of the Arc Transcriber v2 tag layer for calibration (evaluation only; never trains), the input of
tools/at2_calibrate.py.

    python tools/dump_at2_calib.py --code MODEL_CODE --asr final_asr.nemo --tag final_tag.pt --labels LABEL_PACK \
        --sets dev/SOURCE=SHARD_DIR [...] --out OUT_DIR [--per_source 800] [--att 70,1]

--code: the training recipe's folder (train/, model/, stage1/: data loading, label packs, the tag model), which is not
part of this repository. Items, word alignment (hyp words projected onto the gold words) and masks are those of the
recipe's evaluation. Two paths: audio (audio + the model's own RNNT words) and text (gold words alone). Kept per item:
word heads -> logits [W, n] (fp16) with gold and mask where the head is labelled; utterance heads (cls / soft / bin /
mbin / soft_mb) -> logits [n] with gold and mask. Frame, per-second and regression heads are not kept.
Output: OUT_DIR/{audio,text}.pkl = dict(items=[dict(src, id, words, h={head: {lg, g, m}})], vocab, dims, heads).
Fit on a dev split only; dump the test split separately and evaluate it once.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, os, pickle, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--asr", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--labels", required=True); ap.add_argument("--sets", nargs="+", required=True)
ap.add_argument("--per_source", type=int, default=800); ap.add_argument("--att", default="70,1")
ap.add_argument("--out", required=True); ap.add_argument("--batch_dur", type=float, default=400.0); ap.add_argument("--max_bs", type=int, default=96)
A = ap.parse_args()
sys.path[:0] = [os.path.join(A.code, "train"), os.path.join(A.code, "model"), os.path.join(A.code, "stage1")]
import numpy as np, torch
import eval_asr as E
import data as D
import evaluate as EV
from labels import ALL_HEADS as HEADS
from tag_model import TagLayer

m = E.load_model(A.asr)
ck = torch.load(A.tag, map_location="cpu", weights_only=False)
tag = TagLayer(ck["head_dims"], **ck["tag_cfg"]).cuda(); tag.load_state_dict(ck["tag"]); tag.eval()
n_tok = ck["tag_cfg"]["n_tok"]; dims = ck["head_dims"]
targets = D.Targets(dims, ck["zstats"])
store = D.LabelStore(A.labels, sorted({s.split("=", 1)[0].split("/")[-1] for s in A.sets}), {})
items_by_src = {}
for spec in A.sets:
    name, path = spec.split("=", 1)
    items_by_src[name] = [(c, a, r, store.get(c)) for c, a, r in E.iter_set(path, A.per_source or None) if r.strip()]
tok = D.CachedTok(m.tokenizer)
dev = next(m.parameters()).device
m.eval()
att = [int(x) for x in A.att.split(",")]
m.encoder.set_default_att_context_size(att)
dump = {"audio": [], "text": []}
UTT = ("cls", "soft", "bin", "mbin", "soft_mb")


def per_item(path, meta, lg_, tg_, nw):
    for k, lg in lg_.items():
        if k not in HEADS:
            continue
        kind = HEADS[k][0]
        if kind not in ("word", "wbin") + UTT:
            continue
        lg = lg.float().cpu().numpy()
        tg = tg_.get(k)
        Y = tg[0].cpu().numpy() if tg is not None else None
        M = tg[1].cpu().numpy() if tg is not None else None
        for b, md in enumerate(meta):
            if kind in ("word", "wbin"):
                W = min(lg.shape[1], int(nw[b]))
                if W <= 0:
                    continue
                e = dict(lg=lg[b, :W].astype(np.float16))
                if Y is not None:
                    Wy = min(W, Y.shape[1])
                    mm = np.zeros(W, np.float32); mm[:Wy] = M[b, :Wy]
                    if mm.sum() > 0:
                        yy = np.zeros(W, np.int64); yy[:Wy] = Y[b, :Wy]
                        e["g"] = yy; e["m"] = mm
                md["h"][k] = e
            else:
                e = dict(lg=lg[b].astype(np.float32))
                if Y is not None:
                    mb = M[b]
                    if (np.asarray(mb) > 0).any():
                        e["g"] = np.asarray(Y[b], np.float32); e["m"] = np.asarray(mb, np.float32)
                md["h"][k] = e
    dump[path] += meta


t0 = time.time()
for so, items in items_by_src.items():
    order = sorted(range(len(items)), key=lambda i: -len(items[i][1]))
    batches, b = [], []
    for i in order:
        if b and ((len(b) + 1) * len(items[b[0]][1]) / 16000 > A.batch_dur or len(b) >= A.max_bs):
            batches.append(b); b = []
        b.append(i)
    if b:
        batches.append(b)
    for b in batches:
        auds = [items[j][1] for j in b]
        lens = torch.tensor([len(a) for a in auds], device=dev)
        x = torch.zeros(len(auds), int(lens.max()), device=dev)
        for k, a in enumerate(auds):
            x[k, :len(a)] = torch.from_numpy(a)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            p, pl = m.preprocessor(input_signal=x, length=lens)
            enc, el = m.encoder(audio_signal=p, length=pl)
            hx = EV.rnnt_texts(m, enc, el)
            recs = [items[j][3] for j in b]
            words, rows, meta = [], [], []
            for j, h, r in zip(b, hx, recs):
                w = h.split(); gw = D.gold_words(r, items[j][2]); amap = D.align(gw, w)
                words.append(w); rows.append(targets.row(r, amap, True, len(items[j][1]) / 16000))
                meta.append(dict(src=so, id=items[j][0], labelled=r is not None, words=w, gold_words=gw, map=amap,
                                 dur=len(items[j][1]) / 16000, h={}))
            P, PW, NW = D.pieces_for(tok, words, n_tok)
            hh = tag(enc=enc, enc_len=el, pieces=P.to(dev), piece_word=PW.to(dev), n_words=NW.to(dev))
            lg_, tg_ = tag.logits(hh), targets.collate(rows)
            per_item("audio", meta, lg_, tg_, NW.tolist())
    print("audio", so, len(items), f"{time.time() - t0:.0f}s", flush=True)

recs = [(so, it[0], it[3], it[2]) for so, v in items_by_src.items() for it in v if it[3] is not None]
for i in range(0, len(recs), 128):
    ch = recs[i:i + 128]
    words = [D.gold_words(r, t)[:200] for _, _, r, t in ch]
    rows = [targets.row(r, list(range(len(w))), False, None) for (_, _, r, _), w in zip(ch, words)]
    meta = [dict(src=so, id=c, labelled=True, words=w, h={}) for (so, c, _, _), w in zip(ch, words)]
    P, PW, NW = D.pieces_for(tok, words, n_tok)
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        hh = tag(pieces=P.to(dev), piece_word=PW.to(dev), n_words=NW.to(dev))
        lg_, tg_ = tag.logits(hh), targets.collate(rows)
        per_item("text", meta, lg_, tg_, NW.tolist())
print("text", len(recs), f"{time.time() - t0:.0f}s", flush=True)
os.makedirs(A.out, exist_ok=True)
for pth in ("audio", "text"):
    pickle.dump(dict(items=dump[pth], vocab=ck["vocab"], dims=dims, heads={k: HEADS[k][0] for k in dims if k in HEADS}),
                open(f"{A.out}/{pth}.pkl", "wb"), protocol=4)
print("DUMP_DONE", A.out, flush=True)
