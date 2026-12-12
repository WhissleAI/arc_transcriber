"""Reference dumps of the Arc Transcriber v2 tag layer and names linker (PyTorch, CPU, fp32) for build/test_at2_tags,
build/test_at2_link and build/test_at2_api.

    python tools/dump_at2_tags.py --model-code DIR --asr final_asr.nemo --tag final_tag.pt --refset REFSET_DIR \
        --vocab names_vocab.json --out OUT_DIR [--threads 8]

--model-code: a folder with the model's inference modules (tag_model.py, linker.py, labels.py), which are not part of
this repository. REFSET_DIR/refset.jsonl lists the clips ({uid, wav, ref}); wavs are 16 kHz mono. --vocab: a names
vocabulary ({"disp": [...], "kind": [...]}) the 100 / 10,000-entry lists are filled from (the reference names first).
Per clip, OUT_DIR/<uid>/: enc.npy (T, 1024) the offline encoder output at [70,1] (frames >= ref.json T are padding),
a_* (audio + the model's own words) and t_* (the reference words alone): *_pieces, *_piece_word, *_wc (word channel),
*_x0 (trunk input), *_trunk (trunk output), *_lg_<head> (logits); ref.json: the words, pieces, decoded tags (dec_a,
dec_t) and the linker's results for the decoded entity spans and the list names found in the words (link_a, link_t).
OUT_DIR/lists/: list_{10,100,10000}.json and E_<n>.npy (the encoded rows). --enc-from ASR_REF: the audio path reads
the streamed encoder output H and the streamed words of the ASR reference dumps instead.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, json, os, sys, hashlib, math
import numpy as np, soundfile as sf
ap = argparse.ArgumentParser()
for a in ("model_code", "asr", "tag", "refset", "vocab", "out"):
    ap.add_argument("--" + a.replace("_", "-"), dest=a, required=True)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--enc-from", dest="enc_from", default="", help="a folder of the ASR part's reference dumps (<uid>.npz with H, "
                "asr_ref.jsonl): tag the streamed encoder output and words instead of the offline encoder pass")
A = ap.parse_args()
sys.path.insert(0, A.model_code)
import torch
torch.set_num_threads(A.threads)
from omegaconf import open_dict
from nemo.collections.asr.models import ASRModel
from tag_model import TagLayer
from labels import HEADS, EMO5, DIM3, TONE3, STYLES, VM
import linker as LK
REF, OUT = A.refset, A.out
os.makedirs(f"{OUT}/lists", exist_ok=True)
m = ASRModel.restore_from(A.asr, map_location="cpu")
with open_dict(m.cfg.decoding) as dc:
    dc.strategy = "greedy_batch"; dc.greedy.max_symbols = 10
    if "fused_batch_size" in dc:
        dc.fused_batch_size = -1
m.change_decoding_strategy(m.cfg.decoding, verbose=False)
m.eval()
m.encoder.set_default_att_context_size([70, 1])
ck = torch.load(A.tag, map_location="cpu", weights_only=False)
tag = TagLayer(ck["head_dims"], **ck["tag_cfg"]).eval(); tag.load_state_dict(ck["tag"])
lk = LK.NameLinker(**ck["linker_cfg"]).eval(); lk.load_state_dict(ck["linker"])
n_tok = ck["tag_cfg"]["n_tok"]
vocab, zst = ck["vocab"], ck["zstats"]


def pieces_for(words, max_pieces=512):
    """each word tokenised alone with the ASR SentencePiece; pad = n_tok"""
    p, pw = [], []
    for j, w in enumerate(words):
        ids = m.tokenizer.text_to_ids(w) if w else []
        if len(p) + len(ids) > max_pieces:
            break
        p += ids; pw += [j] * len(ids)
    nw = (max(pw) + 1) if pw else 0
    P = torch.full((1, max(1, len(p))), n_tok, dtype=torch.long); PW = torch.full((1, max(1, len(p))), -1, dtype=torch.long)
    if p:
        P[0, :len(p)] = torch.tensor(p); PW[0, :len(p)] = torch.tensor(pw)
    return P, PW, torch.tensor([nw])
FIXED_NAMES = {"emo": EMO5, "dim": DIM3, "tone": TONE3, "ta_styles": STYLES, "vm": VM, "n_spk": ["1", "2", "3+"]}


def head_labels(k):
    kind, vk = HEADS[k][0], HEADS[k][1]
    if isinstance(vk, str):
        return list(vocab.get(vk, []))
    return FIXED_NAMES.get(k, [str(i) for i in range(vk)])


def runs(lab):
    out, cur = [], None
    for i, l in enumerate(lab):
        if cur and (l != cur[0] or i != cur[2]):
            out.append(cur); cur = None
        if l > 0:
            cur = [l, cur[1], i + 1] if cur else [l, i, i + 1]
    if cur:
        out.append(cur)
    return out


def decode(lg, W, T):
    """logits dict -> decoded tags (the spec mirrored by libarc)"""
    o = {}
    for k, x in lg.items():
        kind = HEADS[k][0]; x = x[0].float()
        labs = head_labels(k)
        if kind == "word":
            p = x.softmax(-1); a = x.argmax(-1).tolist()
            o[k] = dict(argmax=a, spans=[dict(label=labs[l] if l < len(labs) else str(l), w0=s, w1=e,
                                            p=float(p[s:e, l].mean())) for l, s, e in runs(a)])
        elif kind == "wbin":
            p = torch.sigmoid(x[:, 0]); a = (p >= 0.5).long().tolist()
            o[k] = dict(on=a, spans=[dict(w0=s, w1=e, p=float(p[s:e].mean())) for _, s, e in runs(a)])
        elif kind == "cls":
            p = x.softmax(-1); i = int(x.argmax())
            o[k] = dict(label=labs[i] if i < len(labs) else str(i), idx=i, p=float(p[i]))
        elif kind == "soft":
            o[k] = dict(p=x.softmax(-1).tolist(), labels=labs)
        elif kind in ("bin",):
            o[k] = dict(p=float(torch.sigmoid(x[0])))
        elif kind in ("mbin", "soft_mb"):
            o[k] = dict(p=torch.sigmoid(x).tolist(), labels=labs)
        elif kind == "reg":
            o[k] = dict(value=[float(x[i]) * zst[f"{k}:{i}"][1] + zst[f"{k}:{i}"][0] if f"{k}:{i}" in zst else float(x[i])
                               for i in range(x.shape[0])], labels=labs)
        elif kind == "frame":
            p = torch.sigmoid(x); on = p >= 0.5
            ev = []
            for c in range(p.shape[1]):
                for _, s, e in runs(on[:, c].long().tolist()):
                    ev.append(dict(label=labs[c] if c < len(labs) else str(c), f0=s, f1=e, p=float(p[s:e, c].mean())))
            o[k] = dict(events=ev)
        elif kind == "sec":
            T = x.shape[0]
            S = max(1, math.ceil(T * 0.08))
            idx = (torch.arange(T) * 0.08).floor().long().clamp(max=S - 1)
            pool = torch.zeros(S, x.shape[1]).index_add_(0, idx, x) / torch.zeros(S).index_add_(0, idx, torch.ones(T)).clamp(min=1)[:, None]
            o[k] = dict(p_sec=torch.sigmoid(pool).tolist())
        elif kind == "fbin":
            p = torch.sigmoid(x[:, 0]); o[k] = dict(on=[_ for _ in runs((p >= 0.5).long().tolist())])
    return o


def save(d, name, a):
    np.save(f"{d}/{name}.npy", np.ascontiguousarray(np.asarray(a, np.float32)))


hooks = {}
def run_tag(d, pre, enc, el, words):
    P, PW, NW = pieces_for(words)
    cap = {}
    h1 = tag.word.register_forward_hook(lambda mod, i, o: cap.__setitem__("wc", o.detach()))
    h2 = tag.trunk.register_forward_hook(lambda mod, i, o: cap.__setitem__("trunk_raw", o.detach()))
    h3 = tag.trunk.register_forward_pre_hook(lambda mod, a, kw: cap.__setitem__("x0", (a[0] if a else kw["src"]).detach()), with_kwargs=True)
    with torch.inference_mode():
        h = tag(enc=enc, enc_len=el, pieces=P, piece_word=PW, n_words=NW) if enc is not None else tag(pieces=P, piece_word=PW, n_words=NW)
        lg = tag.logits(h)
    h1.remove(); h2.remove(); h3.remove()
    save(d, f"{pre}_pieces", P[0]); save(d, f"{pre}_piece_word", PW[0])
    if "wc" in cap:
        save(d, f"{pre}_wc", cap["wc"][0])
    save(d, f"{pre}_x0", cap["x0"][0])
    trunk = torch.cat([h["cls"][:, None]] + ([h["audio"]] if h["audio"] is not None else []) + ([h["words"]] if h["words"] is not None else []), 1)
    save(d, f"{pre}_trunk", trunk[0])
    for k, x in lg.items():
        save(d, f"{pre}_lg_{k}", x[0])
    return h, lg, int(NW[0]), P[0].tolist()


# ---------------------------------------------------------------- names lists
v = json.load(open(A.vocab))
REFNAMES = [("Lady Antebellum", "organization", []), ("David Kato", "person", []), ("Jabari Smith Jr.", "person", ["Jabari Smith"]),
            ("Kevin Durant", "person", ["Durant"]), ("Lancashire", "team", []), ("Hilton", "organization", []),
            ("Pleiades", "celestial", []), ("Earthrise", "event", []), ("Emeka Tanaka", "person", []), ("iPhone", "product", []),
            ("Copeland", "person", []), ("Titian", "person", []), ("Holbein", "person", []), ("International Space Station", "spacecraft", ["ISS"]),
            ("Houston", "place", []), ("European Commission", "organization", ["the Commission"]), ("America", "place", ["United States", "USA"]),
            ("Ebb and Flow", "spacecraft", ["GRAIL"]), ("Carter", "person", []), ("City Radio", "organization", ["cityradio"])]
ref_keys = {LK.spoken(n) for n, _, _ in REFNAMES}
vkeys = v.get("keys") or [LK.spoken(d) for d in v["disp"]]
pool = [(v["disp"][i], v["kind"][i]) for i in range(len(v["disp"])) if vkeys[i] not in ref_keys]
lists = {}
for L in (10, 100, 10000):
    nref = {10: 6, 100: 14, 10000: len(REFNAMES)}[L]
    ents = [dict(name=n, kind=k, aliases=a) for n, k, a in REFNAMES[:nref]]
    ents += [dict(name=n, kind=k, aliases=[]) for n, k in pool[:L - nref]]
    ents.sort(key=lambda e: hashlib.sha1(e["name"].encode()).hexdigest())   # names not at the front
    lists[L] = ents
    json.dump(ents, open(f"{OUT}/lists/list_{L}.json", "w"), indent=0)
idx = {L: LK.ListIndex(lk, e, device="cpu") for L, e in lists.items()}
for L, ix in idx.items():
    np.save(f"{OUT}/lists/E_{L}.npy", ix.E.numpy().astype(np.float32))


def link_all(h, words, spans, tags):
    if not spans or h["words"] is None:
        return {}
    sp = torch.tensor([[0, a, b] for a, b in spans], dtype=torch.long)
    heard = [" ".join(words[a:b]) for a, b in spans]
    out = {}
    hk = [LK.spoken(x) for x in heard]
    mf, mo = LK.pack_ids([LK.ngram_ids(LK.trim_key(k) or k) for k in hk])
    with torch.inference_mode():
        q, kl, ctx = lk.mention(h["words"].float(), sp, mf, mo)
    for L, ix in idx.items():
        with torch.inference_mode():
            res = LK.link_spans(lk, h["words"].float(), sp, heard, ix)
        wl = [dict(w=w) for w in words]
        recs = LK.names_records(wl, spans, res, ix, tags=tags)
        out[str(L)] = dict(results=res, decide=[LK.decide(r) for r in res], records=recs)
    return dict(spans=spans, heard=heard, heard_keys=hk, m_ids=[LK.ngram_ids(LK.trim_key(k) or k) for k in hk], q=q.tolist(),
                kind_logits=kl.tolist(), lists=out)


def name_spans(words, dec):
    """linkable spans: decoded ent spans whose type maps to a list kind, plus any list name found verbatim in the words"""
    sp, tg = [], []
    for s in dec.get("ent", {}).get("spans", []):
        if LK.type_kind(s["label"]) is not None and s["w1"] - s["w0"] <= 8:
            sp.append((s["w0"], s["w1"])); tg.append(s["label"])
    keys = [LK.spoken(w) for w in words]
    for n, _, al in REFNAMES:
        for f in [n] + al:
            k = LK.spoken(f).split()
            for i in range(len(keys) - len(k) + 1):
                if [x for x in keys[i:i + len(k)]] == k and (i, i + len(k)) not in sp:
                    sp.append((i, i + len(k))); tg.append("list_match")
    return sp, tg


rows = [json.loads(l) for l in open(f"{REF}/refset.jsonl")]
streamed = {}
if A.enc_from:
    streamed = {json.loads(l)["uid"]: json.loads(l) for l in open(f"{A.enc_from}/asr_ref.jsonl")}
    rows = [r for r in rows if r["uid"] in streamed]
summary = []
for r in rows:
    d = f"{OUT}/{r['uid']}"; os.makedirs(d, exist_ok=True)
    if A.enc_from:   # the streamed encoder output and words of libarc's ASR reference (c/docs/at2_contract.md)
        z = np.load(f"{A.enc_from}/{r['uid']}.npz")
        Ta = streamed[r["uid"]].get("T_audio") or z["H"].shape[0]   # the frames covering the clip (not the tail pad)
        enc = torch.from_numpy(np.ascontiguousarray(z["H"][:Ta].T))[None].float(); el = torch.tensor([enc.shape[2]])
        hyp, ids = streamed[r["uid"]]["text"], [int(t) for t in z["ids"]]
    else:
        a, sr = sf.read(f"{REF}/{r['wav']}", dtype="float32")
        x = torch.from_numpy(a)[None]; ln = torch.tensor([len(a)])
        with torch.inference_mode():
            p, pl = m.preprocessor(input_signal=x, length=ln)
            enc, el = m.encoder(audio_signal=p, length=pl)
            hx = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=el, return_hypotheses=True)
            hx = hx[0] if isinstance(hx, tuple) else hx
        hyp = hx[0].text
        ids = [int(t) for t in hx[0].y_sequence]
    save(d, "enc", enc[0].T)
    own = hyp.split(); gold = r["ref"].split()[:200]
    T = int(el[0])
    ha, la, nwa, pa = run_tag(d, "a", enc, el, own)
    ht, lt, nwt, pt = run_tag(d, "t", None, None, gold)
    da, dt = decode(la, nwa, T), decode(lt, nwt, 0)
    spa, tga = name_spans(own, da); spt, tgt = name_spans(gold, dt)
    ref = dict(uid=r["uid"], T_full=int(enc.shape[2]), hyp=hyp, rnnt_ids=ids, own=own, gold=gold, T=T, n_words_a=nwa, n_words_t=nwt,
               pieces_a=pa, pieces_t=pt, dec_a=da, dec_t=dt, link_a=link_all(ha, own, spa, tga), link_t=link_all(ht, gold, spt, tgt))
    json.dump(ref, open(f"{d}/ref.json", "w"))
    summary.append(dict(uid=r["uid"], T=T, W=nwa, n_link_a=len(spa), n_link_t=len(spt), ent_a=[(s["label"], " ".join(own[s["w0"]:s["w1"]])) for s in da.get("ent", {}).get("spans", [])]))
    print(r["uid"], T, nwa, len(spa), len(spt), hyp[:60], flush=True)
json.dump(dict(heads={k: dict(kind=HEADS[k][0], labels=head_labels(k)) for k in ck["head_dims"]}, utts=summary), open(f"{OUT}/index.json", "w"), indent=1)
print("DUMP_DONE", len(summary))
