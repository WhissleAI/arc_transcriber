"""Export the Arc Transcriber v2 tag layer and names linker for libarc (arc_at2_tags_* / arc_at2_link_*).

    python tools/export_at2_tags.py --tag final_tag.pt --asr final_asr.nemo --out MODEL/tags [--bag-f16]

Reads only the checkpoint's state dicts and metadata (torch.load); no model code is imported. Writes MODEL/tags/:

    tags.json            format "arc-at2-tags" v1: trunk / word channel dims, the heads in output order (name, kind,
                         size, labels, regression z-stats), linker dims, decision thresholds, list kinds
    tags.safetensors     TagLayer weights, float32, the checkpoint's names ("word.enc.layers.0.self_attn.in_proj_weight");
                         with --int8 the linear weights as int8 + a float16 scale per row (libarc's packed layout)
                         A checkpoint with early-layer branches (1step Arc Full: ev_tap, head_pool) adds their weights
                         ("ev_tap.*", "head_pool.*"; the causal conv as [d, k*d], oldest frame first) and tags.json
                         "early" (needs libarc >= 1.8.0 and an asr/ exported with --early)
    linker.safetensors   NameLinker weights, float32 (names.bag.weight [262144, 192] float16 with --bag-f16: half the
                         size, link decisions checked identical on the reference set)
    tokenizer.model      the ASR SentencePiece model (words are re-tokenised one at a time for the word channel)

Weights are not in git; see c/docs/at2_internals.md for the folder layout. Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0.
"""
import argparse, hashlib, json, os, struct, tarfile

import numpy as np

# head kinds and the label lists of the fixed-size heads (the checkpoint's vocab holds the categorical ones)
HEADS = [  # (name, kind, vocab key or None)
    ("ent", "word", "entity"), ("num", "word", "number"), ("pii", "word", "pii"), ("tox", "word", "tox"), ("claim_w", "wbin", None),
    ("pii_ask", "bin", None), ("safety", "mbin", "safety"), ("intent_lg", "cls", "intent_lg"), ("intent_j2", "cls", "intent_j2"),
    ("intent2", "cls", "intent2"), ("slurp", "cls", "slurp"), ("act", "cls", "act"), ("subject", "cls", "subject"),
    ("subject_llm", "cls", "subject_llm"), ("tt_informal", "bin", None), ("tt_confhes", "bin", None), ("tt_sarcasm", "bin", None),
    ("claim", "bin", None), ("claim_cw", "bin", None), ("emo", "soft", None), ("dim", "reg", None), ("tone", "reg", None),
    ("ta_rate", "cls", "ta_rate"), ("ta_pitch", "cls", "ta_pitch"), ("ta_styles", "soft_mb", None), ("role", "cls", "role"),
    ("gender", "cls", "gender"), ("syn", "bin", None), ("n_spk", "cls", None), ("overlap", "bin", None), ("ovl_speech", "bin", None),
    ("pausing", "cls", "pausing"), ("vm", "reg", None), ("events", "frame", "events"), ("ast", "sec", None), ("splice", "fbin", None),
    ("chg", "fbin", None),
    # [stage 3] utterance safety heads (multi-label sigmoid); labels from the checkpoint vocab
    ("usafe", "mbin", "usafe"), ("uchild", "mbin", "uchild"),
    # 1step Arc Mini / Full (at2_small, v4+): simulated far-field / room heads (utterance and per-frame), speech-stutter events
    # (research signal, never a diagnosis) and turn-taking. Utterance heads on CLS, frame heads on the 80 ms frame rows, as above.
    ("sim_dist", "cls", None), ("sim_drr", "cls", None), ("sim_drr_db", "reg", None), ("sim_t60", "cls", None),
    ("sim_room", "cls", None), ("sim_far", "bin", None), ("sim_nint", "cls", None), ("sim_ovl", "cls", None),
    ("sim_reldist", "cls", None), ("sim_ovl_f", "fbin", None), ("sim_dom_f", "frame", None),
    ("speech_stutter", "mbin", None), ("turn_taking", "mbin", None)]
# heads a checkpoint may hold that libarc cannot run: dropped with --drop-vertical (the stage-4 vertical entity heads need the
# vertical input libarc does not have). Anything else unknown is refused.
VERTICAL = ("ent_x", "ent_n")
NOT_YET = "<not_yet>"   # [stage 3] prefix-training class appended to utterance cls heads ("hold the read-out")
FIXED = {"emo": ["neutral", "happy", "angry", "sad", "surprised"], "dim": ["arousal", "dominance", "valence"],
         "tone": ["speed", "pitch", "volume"], "ta_styles": ["whisper", "shout", "laughing_speech", "crying_speech", "singing_speech"],
         "vm": ["wps", "wps_voiced", "voiced_frac", "n_pause", "pause_mean_s", "pause_max_s", "pause_frac", "f0_mean_hz", "f0_sd_hz",
                "f0_sd_st", "f0_p10", "f0_p90", "loud_mean_db", "loud_sd_db", "rms_dbfs", "jitter_local", "shimmer_local", "hnr_db"],
         "n_spk": ["1", "2", "3+"], "ta_rate": ["style.rate.slow", "style.rate.normal", "style.rate.fast"],
         "ta_pitch": ["style.pitch_range.monotone", "style.pitch_range.normal", "style.pitch_range.expressive"],
         "sim_dist": ["near", "mid", "far"], "sim_drr": ["drr_gt10db", "drr_3_10db", "drr_m3_3db", "drr_lt_m3db"],
         "sim_drr_db": ["drr_db"], "sim_t60": ["t60_lt0.3s", "t60_0.3_0.6s", "t60_0.6_1.0s", "t60_gt1.0s"],
         "sim_room": ["small", "office", "meeting", "hall"], "sim_far": ["far_field"],
         "sim_nint": ["0", "1", "2", "3+"], "sim_ovl": ["0", "lt10pct", "10_20pct", "20_40pct", "gt40pct"],
         "sim_reldist": ["nearer", "similar", "farther"], "sim_ovl_f": ["overlap"],
         "sim_dom_f": ["target", "interferer", "both", "none"],
         "speech_stutter": ["speech_stutter_any", "speech_stutter_block", "speech_stutter_prolongation",
                            "speech_stutter_sound_rep", "speech_stutter_word_rep", "speech_stutter_interjection"],
         "turn_taking": ["turn_backchannel", "turn_interrupt_onset"]}
KINDS = ["other", "person", "organization", "place", "team", "product", "event", "law", "work", "lunar_feature", "spacecraft",
         "celestial", "mission"]
KIND_ALIAS = {"crew": "person", "vehicle": "spacecraft", "site": "lunar_feature", "org": "organization", "work_product": "work"}


def write_safetensors(path, tensors, meta=None):
    hdr, off, blobs = {}, 0, []
    for k, a in tensors.items():
        a = np.ascontiguousarray(a)
        dt = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16", np.dtype(np.int8): "I8"}[a.dtype]
        b = a.tobytes()
        hdr[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    if meta:
        hdr["__metadata__"] = meta
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h)
        for b in blobs:
            f.write(b)


def early_part(ck, heads, d_enc):
    """the checkpoint's early-layer branches -> (tags.json "early" or None, {tensor name: float32 array})"""
    cfgs = {k: ck[k + "_cfg"] for k in ("ev_tap", "head_pool") if ck.get(k)}
    if not cfgs:
        return None, {}
    taps = [list(c["taps"]) for c in cfgs.values()]
    assert all(t == taps[0] for t in taps), f"branches read different layers: {taps}"
    kinds, sizes = {h["name"]: h["kind"] for h in heads}, {h["name"]: h["n"] for h in heads}
    out, sd = dict(version=1, layers=taps[0]), {}
    for k, c in cfgs.items():
        assert c["version"] == 1 and c["d_enc"] == d_enc, (k, c)
        for h, n in c["heads"].items():
            assert sizes.get(h) == n, f"{k}: head {h} has {n} outputs, the exported head {sizes.get(h)}"
        for n, v in ck[k].items():
            v = v.float().numpy()
            if k == "ev_tap" and n == "conv.weight":      # [d, d, kernel] -> [d, kernel * d], the oldest frame's columns first
                assert v.shape == (c["d"], c["d"], c["k"]), v.shape
                v = v.transpose(0, 2, 1).reshape(c["d"], -1)
            sd[f"{k}.{n}"] = v
    if "ev_tap" in cfgs:
        c = cfgs["ev_tap"]
        assert all(kinds[h] in ("frame", "sec", "fbin") for h in c["heads"]), c["heads"]
        out["ev_tap"] = dict(d=c["d"], k=c["k"], heads=list(c["heads"]))
    if "head_pool" in cfgs:
        c = cfgs["head_pool"]
        assert c["pool"] == "mean" and all((kinds[h] in ("frame", "sec", "fbin")) == (h in c["frame"]) for h in c["heads"]), c
        out["head_pool"] = dict(d=c["d"], heads=list(c["heads"]), frame=list(c["frame"]), pool="mean")
    return out, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="final_tag.pt (tag layer + linker state dicts)")
    ap.add_argument("--asr", default="", help="the ASR .nemo (for its tokenizer.model)")
    ap.add_argument("--tok", default="", help="the word-channel SentencePiece model, instead of taking it from --asr")
    ap.add_argument("--no-linker", action="store_true", help="write no linker.safetensors (tags.json says linker.shipped = false)")
    ap.add_argument("--drop-vertical", action="store_true",
                    help="drop the stage-4 vertical heads (ent_x, ent_n) and fold the vertical embedding row --vert into the "
                         "type embedding (libarc has no vertical input; the trunk input is then identical)")
    ap.add_argument("--vert", type=int, default=0, help="with --drop-vertical: the vertical row to fold (0 = generic)")
    ap.add_argument("--asr-desc", default="", help="tags.json sources.asr text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bag-f16", action="store_true")
    ap.add_argument("--int8", action="store_true", help="tag layer matrices as int8 (per-row symmetric scale; libarc's packed layout)")
    ap.add_argument("--t-link", type=float, default=0.5)
    ap.add_argument("--t-nil", type=float, default=0.5)
    ap.add_argument("--keep-not-yet", action="store_true",
                    help="stage 3: keep the NOT_YET row of cls heads (default: dropped, so finals never read '<not_yet>'; libarc has no hold rule yet)")
    a = ap.parse_args()
    import torch
    assert a.asr or a.tok, "--asr or --tok is needed (the word-channel tokenizer)"
    ck = torch.load(a.tag, map_location="cpu", weights_only=False)
    os.makedirs(a.out, exist_ok=True)
    t = dict(ck["tag"])
    folded = None
    if a.drop_vertical:
        for k in [k for k in t if k.startswith("heads.") and k.split(".")[1] in VERTICAL]:
            del t[k]
        if "s4_vemb.weight" in t:
            v = t.pop("s4_vemb.weight")[a.vert].float()
            t["typ.weight"] = t["typ.weight"].float() + v[None]
            folded = dict(vert=a.vert, norm=round(float(v.norm()), 6))
        for k in [k for k in t if k.startswith("s4_mask_") or k == "ctx_typ"]:
            del t[k]
    left = [k for k in t if k.startswith("s4")]
    assert not left, f"stage-4 tensors left (use --drop-vertical): {left[:4]}"
    sd = {k: v.float().numpy() for k, v in t.items()}
    hd, voc, zst = ck["head_dims"], ck["vocab"], ck["zstats"]
    heads = []
    dropped_ny = []
    extra = [k[len("heads."):-len(".weight")] for k in sd if k.startswith("heads.") and k.endswith(".weight")]
    unknown = sorted(set(extra) - {h for h, _, _ in HEADS})
    assert not unknown, f"heads in the checkpoint the exporter does not know: {unknown}"
    for name, kind, vk in HEADS:
        if f"heads.{name}.weight" not in sd:
            continue
        n = int(sd[f"heads.{name}.weight"].shape[0])
        assert n == hd[name], (name, n, hd[name])
        labs = list(voc.get(vk, [])) if vk else list(FIXED.get(name, []))
        if kind == "cls" and NOT_YET in labs[:n] and not a.keep_not_yet:
            j = labs.index(NOT_YET)
            for suf in ("weight", "bias"):
                k_ = f"heads.{name}.{suf}"
                if k_ in sd:
                    sd[k_] = np.delete(sd[k_], j, axis=0)
            labs = labs[:j] + labs[j + 1:]
            n -= 1
            dropped_ny.append(name)
        labs = (labs + [str(i) for i in range(len(labs), n)])[:n]
        h = dict(name=name, kind=kind, n=n, labels=labs)
        if kind == "reg":
            h["zstats"] = [[zst[f"{name}:{i}"][0], zst[f"{name}:{i}"][1]] if f"{name}:{i}" in zst else [0.0, 1.0] for i in range(n)]
        heads.append(h)
    cfg = ck["tag_cfg"]
    sd["cls"] = sd["cls"].reshape(-1)
    early, esd = early_part(ck, heads, cfg["d_enc"])
    sd.update(esd)
    meta = {"format": "arc-at2-tags"}
    if a.int8:   # every linear weight of the trunk, word channel, audio projection and heads: q int8 [O, K], s float16 [O]
        lay = {}
        for k in [k for k, v in sd.items() if v.ndim == 2 and (k.endswith("_weight") or k.endswith(".weight")) and
                  not k.startswith(("word.emb", "word.pos", "wpos", "typ"))]:
            w = sd.pop(k)
            sc = np.maximum(np.abs(w).max(1), 1e-12) / 127.0
            sc16 = sc.astype(np.float16)
            q = np.clip(np.rint(w / sc16.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
            sd[k + "::q"], sd[k + "::s"] = q, sc16
            lay[k] = {"s": "int8", "shape": list(w.shape)}
        meta["steertts_quant"] = json.dumps({"layout": lay}, separators=(",", ":"))
    write_safetensors(f"{a.out}/tags.safetensors", sd, meta)
    ship_linker = not a.no_linker and ck.get("linker") is not None
    if ship_linker:
        ls = {k: v.float().numpy() for k, v in ck["linker"].items()}
        ls["log_tau"] = ls["log_tau"].reshape(1)
        if a.bag_f16:
            ls["names.bag.weight"] = ls["names.bag.weight"].astype(np.float16)
        write_safetensors(f"{a.out}/linker.safetensors", ls, {"format": "arc-at2-linker"})
    if a.tok:
        open(f"{a.out}/tokenizer.model", "wb").write(open(a.tok, "rb").read())
    else:
        with tarfile.open(a.asr) as tf:
            mem = [m for m in tf.getmembers() if m.name.endswith("tokenizer.model")][0]
            open(f"{a.out}/tokenizer.model", "wb").write(tf.extractfile(mem).read())
    meta = dict(format="arc-at2-tags", version=1, step=ck.get("step"),
                tag=dict(n_tok=cfg["n_tok"], d_enc=cfg["d_enc"], d=cfg["d"], n_layers=cfg["n_layers"], heads=cfg["heads"],
                         wc_layers=cfg["wc_layers"], ff=4 * cfg["d"], max_pieces=512, max_words=1024, frame_s=0.08, ln_eps=1e-5),
                heads=heads, not_yet_dropped=dropped_ny, linker=dict(ck.get("linker_cfg") or {}, t_link=a.t_link, t_nil=a.t_nil, kinds=KINDS, kind_alias=KIND_ALIAS,
                                         bag_dtype="F16" if a.bag_f16 else "F32", shipped=ship_linker),
                sources=dict(asr=a.asr_desc or "nemotron-speech-streaming-en-0.6b fine-tuned (Arc Transcriber v2 release checkpoint)",
                             tokenizer="the Arc Transcriber v2 SentencePiece BPE, 1024 pieces"))
    if early:
        meta["early"] = early
    if a.drop_vertical:
        meta["vertical"] = dict(dropped=[h for h in VERTICAL], folded=folded)
    json.dump(meta, open(f"{a.out}/tags.json", "w"), indent=1)
    for f in ("tags.safetensors",) + (("linker.safetensors",) if ship_linker else ()) + ("tokenizer.model", "tags.json"):
        h = hashlib.sha256(open(f"{a.out}/{f}", "rb").read()).hexdigest()
        print(f"{f}\t{os.path.getsize(f'{a.out}/{f}')}\t{h}")


if __name__ == "__main__":
    main()
