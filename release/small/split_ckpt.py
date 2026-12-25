#!/usr/bin/env python3
"""Split a 1step Arc Mini / Full training checkpoint into the small files build_small_release.py reads, where the
checkpoint lives (it is 2-5 GB with the optimizer state; the split files are what ships, plus the Hindi head).

    python release/small/split_ckpt.py --backbone mini --ckpt last.pt --out DIR
    python release/small/split_ckpt.py --backbone full --ckpt last.pt --base-nemo arc_full_asr.nemo --out DIR

mini -> arc_mini_asr.pt (enc / dec / proj_out / config / tokenizer_json), arc_mini_aed_tag.pt, arc_mini_aed_hindi.pt
        (when the checkpoint has a Hindi head); the transcript model's config and tokenizer come from --mini-asr-template
        (an earlier arc_mini_asr.pt of the same architecture) since the checkpoint holds only state dicts.
full -> arc_full_asr.nemo (--base-nemo's config + tokenizer, every weight from the checkpoint, strict), arc_full_tag.pt.
Both write export.json (step, checkpoint sha256, what was left out). torch only (+ nemo_toolkit for full). Reads the
checkpoint memory-mapped; run it under nice / a CPU cap on a training box.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, hashlib, json, os


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


TAG_KEYS = ("tag", "tag_cfg", "head_dims", "vocab", "zstats", "linker", "linker_cfg", "ev_tap", "ev_tap_cfg", "head_pool", "head_pool_cfg", "step")
SKIP = ("opt", "cycle", "rng", "created")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["mini", "full"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-nemo", default="")
    ap.add_argument("--mini-asr-template", default="", help="mini: an arc_mini_asr.pt for config / tokenizer_json")
    ap.add_argument("--mini-asr", default="", help="mini: the ASR as its own file (kind mini_aed: enc, dec, proj_out, config, "
                    "tokenizer_json; a frozen best_asr.pt) when --ckpt holds the tag side only (best_tag.pt)")
    a = ap.parse_args()
    import torch
    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    step = int(ck.get("step") or 0)
    man = dict(backbone=a.backbone, ckpt=os.path.abspath(a.ckpt), ckpt_sha256=sha256(a.ckpt), step=step, files={})
    used = set(TAG_KEYS) | {"asr"} | set(SKIP)
    if a.backbone == "full":
        from nemo.collections.asr.models import ASRModel
        nm = ASRModel.restore_from(a.base_nemo, map_location="cpu")
        sd = {k[3:]: v for k, v in ck["asr"].items() if k.startswith("nm.")}
        assert len(sd) == len(ck["asr"]), "asr keys outside nm."
        own = nm.state_dict()
        miss = [k for k in own if k not in sd]
        unexp = [k for k in sd if k not in own]
        assert not miss and not unexp, (miss[:5], unexp[:5])
        for k, v in sd.items():
            assert own[k].shape == v.shape, (k, own[k].shape, v.shape)
        nm.load_state_dict(sd, strict=True)
        p = os.path.join(a.out, "arc_full_asr.nemo")
        nm.save_to(p)
        man["files"]["asr"] = p
        man["base_nemo_sha256"] = sha256(a.base_nemo)
        tp = os.path.join(a.out, "arc_full_tag.pt")
    elif a.mini_asr:
        assert "asr" not in ck, "--mini-asr with a checkpoint that has its own asr"
        src = torch.load(a.mini_asr, map_location="cpu", weights_only=False)
        assert src.get("kind") == "mini_aed" and all(k in src for k in ("enc", "dec", "proj_out", "config", "tokenizer_json"))
        out = {k: src[k] for k in ("kind", "enc", "dec", "proj_out", "config", "tokenizer_json")}
        man["mini_asr"] = os.path.abspath(a.mini_asr)
        man["mini_asr_sha256"] = sha256(a.mini_asr)
        p = os.path.join(a.out, "arc_mini_asr.pt")
        torch.save(out, p)
        man["files"]["asr"] = p
        if ck.get("hindi") is not None:
            hp = os.path.join(a.out, "arc_mini_aed_hindi.pt")
            torch.save(dict(hindi={k: v.clone() for k, v in ck["hindi"].items()}, hindi_cfg=ck["hindi_cfg"], step=step), hp)
            man["files"]["hindi"] = hp
        used |= {"hindi", "hindi_cfg"}
        tp = os.path.join(a.out, "arc_mini_aed_tag.pt")
    else:
        asr = ck["asr"]
        tmpl = torch.load(a.mini_asr_template, map_location="cpu", weights_only=False) if a.mini_asr_template else None
        part = lambda pre: {k[len(pre):]: v.clone() for k, v in asr.items() if k.startswith(pre)}
        enc, dec, po = part("enc."), part("dec."), part("proj_out.")
        assert len(enc) + len(dec) + len(po) == len(asr), [k for k in asr if not k.startswith(("enc.", "dec.", "proj_out."))][:5]
        out = dict(kind="mini_aed", enc=enc, dec=dec, proj_out=po)
        if tmpl is not None:
            out["config"], out["tokenizer_json"] = tmpl["config"], tmpl["tokenizer_json"]
        p = os.path.join(a.out, "arc_mini_asr.pt")
        torch.save(out, p)
        man["files"]["asr"] = p
        if ck.get("hindi") is not None:
            hp = os.path.join(a.out, "arc_mini_aed_hindi.pt")
            torch.save(dict(hindi={k: v.clone() for k, v in ck["hindi"].items()}, hindi_cfg=ck["hindi_cfg"], step=step), hp)
            man["files"]["hindi"] = hp
        used |= {"hindi", "hindi_cfg"}
        tp = os.path.join(a.out, "arc_mini_aed_tag.pt")
    torch.save({k: ck[k] for k in TAG_KEYS if k in ck}, tp)
    man["files"]["tag"] = tp
    man["not_exported"] = sorted(k for k in ck if k not in used)
    for k, f in list(man["files"].items()):
        man["files"][k] = dict(path=f, sha256=sha256(f), bytes=os.path.getsize(f))
    json.dump(man, open(os.path.join(a.out, "export.json"), "w"), indent=1)
    print("SPLIT_OK", json.dumps(man))


if __name__ == "__main__":
    main()
