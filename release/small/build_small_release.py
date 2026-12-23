#!/usr/bin/env python3
"""Build a 1step Arc Mini / 1step Arc Full release folder (the libarc layout) from one training checkpoint.

    python release/small/build_small_release.py --backbone full --ckpt last.pt --tag v6b-8271 --out OUT \
        --base-nemo arc_full_asr.nemo [--val VAL_8000.json] [--calibration calibration.json]
    python release/small/build_small_release.py --backbone mini --split DIR --tag v6-9015 --out OUT \
        --hindi-vocab hindi_vocab.json [--val VAL_8000.json] [--moon-dtype f16|f32] [--no-hindi]

Inputs
  full  --snap: the trainer's snapshot folder (snaps/s<STEP>/: asr.nemo, tag.pt, step.json), complete as it is; or
        --ckpt: the trainer's last.pt / best checkpoint (asr = NeMo state dict under "nm.", tag, linker, head_dims, vocab,
        zstats), or --split DIR holding arc_full_tag.pt + arc_full_asr.nemo made where the checkpoint lives (split_ckpt.py).
        --base-nemo: any .nemo of the same architecture and transcript vocabulary (the 1step Arc Full export's
        arc_full_asr.nemo): its config and tokenizer are kept, every weight is replaced from the checkpoint (strict).
  mini  --split: a folder with arc_mini_asr.pt (enc / dec / proj_out / config / tokenizer_json), arc_mini_aed_tag.pt
        (tag, tag_cfg, head_dims, vocab, zstats), export.json and, for the Hindi line, arc_mini_aed_hindi.pt (hindi,
        hindi_cfg): what split_ckpt.py writes where the 4.7 GB checkpoint lives.
        --template (default release/small/mini_template): the transcript settings, the Moonshine folder's non-weight
        files, the word-channel tokenizer and LICENSE.

Output (OUT/)
  full  asr/ (ONNX Runtime graphs, lookaheads 70,13 / 70,6 / 70,1), tags/ (tag layer + names linker, libarc C)
  mini  asr/ (config.json + moonshine/: the fine-tuned Moonshine-streaming-tiny transcript model, run by libarc's own C),
        tags/ (tag layer, libarc C; no names linker), hindi/ (optional Hindi line, ONNX Runtime, 8-bit)
  The same layout and calls as 1step Arc Large (arc_at2_open / arc_at2_transcribe / arc_at2_stream_*).
  both  tags/head_quality.json (with --val), calibration.json (with --calibration), NOTICE, MODEL_CARD.md,
        export_source.json, MANIFEST.json, SHA256SUMS (written last; every file read twice).

New heads (v4+ at2_small): sim_* (far-field / room), speech_stutter, turn_taking are exported (c/tools/export_at2_tags.py
knows them; libarc runs any head of a known kind). Not exported: the stage-4 vertical heads ent_x / ent_n (no vertical
input in libarc; the generic vertical row is folded into the type embedding), and Mini's voice-isolation (enh) head,
which outputs a waveform mask libarc has no runtime for.

Needs torch (+ nemo_toolkit and onnx for --backbone full; onnx + onnxruntime >= 1.22 for the Hindi graph, see --ort-python).
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOLS = os.path.join(REPO, "c", "tools")
MIN_LIBARC = "1.7.0"
MIN_LIBARC_EARLY = "1.8.0"   # a checkpoint with early-layer branches (ev_tap, head_pool)
EARLY_KEYS = ("ev_tap", "ev_tap_cfg", "head_pool", "head_pool_cfg")

NOTICE_FULL = """1step Arc Full ({tag})
Copyright (c) 2026 Whissle Inc. Whissle's parts (the fine-tuned speech model weights, the tag layer, heads and names
linker in tags/) are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)
and the Whissle terms in LICENSE; commercial use requires a separate written licence from Whissle Inc. (ksingla@whissle.ai).

asr/ is a fine-tuned ONNX export of NVIDIA stt_en_fastconformer_hybrid_large_streaming_multi (cache-aware streaming
FastConformer, about 115M parameters), licensed under CC-BY-4.0, Copyright NVIDIA Corporation. Changes by Whissle Inc.:
transcript vocabulary replaced by the Arc Transcriber v2 SentencePiece pieces (1,024), encoder and decoder fine-tuned on
the Arc Transcriber v2 data, exported to ONNX for libarc.
"""

NOTICE_MINI = """1step Arc Mini ({tag})
Copyright (c) 2026 Whissle Inc. The Arc weights in this folder (asr/moonshine/model.safetensors as modified by Whissle,
tags/) are licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0) and the
Whissle terms in LICENSE; commercial use requires a separate written licence from Whissle Inc. (ksingla@whissle.ai).

asr/moonshine/ contains a modified version of the Moonshine Streaming tiny speech model by Useful Sensors, Inc. (dba
Moonshine AI) (https://huggingface.co/moonshine-ai/moonshine-streaming-tiny), MIT License; the licence and copyright
notice are retained in asr/moonshine/LICENSE. Modified by Whissle Inc. (fine-tuned encoder and decoder, untied output
layer).
{hindi}"""

NOTICE_HINDI = """
hindi/ (optional Hindi line): the decoder is derived from Meta NLLB-200-distilled-600M
(https://huggingface.co/facebook/nllb-200-distilled-600M), Copyright (c) Meta Platforms, Inc., licensed under CC BY-NC 4.0:
non-commercial use only. Changes by Whissle Inc.: fed from Arc's tag trunk through a bridge Whissle trained, decoder
fine-tuned, vocabulary pruned to the pieces in hindi_vocab.json, exported to ONNX, step graph weights quantized to 8 bits.
"""


def sha256(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def head_quality(val):
    """VAL_<step>.json -> {head: metric, value} for the audio path (what the trainer measured on its dev sets)"""
    q = {}
    for h, m in ((val.get("tags") or {}).get("audio") or {}).items():
        for k in ("token_f1", "macro_auprc", "auprc", "uar", "uar_argmax", "acc", "pearson_mean"):
            if m.get(k) is not None:
                q[h] = dict(metric=k, value=round(float(m[k]), 4))
                break
    return q


def full_split(a, work):
    """checkpoint -> arc_full_asr.nemo (base .nemo's config + tokenizer, every weight from the checkpoint) + arc_full_tag.pt"""
    import torch
    from nemo.collections.asr.models import ASRModel
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    nm = ASRModel.restore_from(a.base_nemo, map_location="cpu")
    sd = {k[3:]: v for k, v in ck["asr"].items() if k.startswith("nm.")}
    other = [k for k in ck["asr"] if not k.startswith("nm.")]
    assert not other, f"asr keys outside nm.: {other[:5]}"
    own = nm.state_dict()
    miss = [k for k in own if k not in sd and "rotary" not in k and "inv_freq" not in k]
    unexp = [k for k in sd if k not in own]
    assert not miss and not unexp, (miss[:5], unexp[:5])
    for k, v in sd.items():
        assert own[k].shape == v.shape, (k, own[k].shape, v.shape)
    nm.load_state_dict(sd, strict=False)
    nemo = os.path.join(work, "arc_full_asr.nemo")
    nm.save_to(nemo)
    tag = {k: ck[k] for k in ("tag", "tag_cfg", "head_dims", "vocab", "zstats", "linker", "linker_cfg", "step") + EARLY_KEYS if k in ck}
    tp = os.path.join(work, "arc_full_tag.pt")
    torch.save(tag, tp)
    extra = sorted(k for k in ck if k not in ("asr", "tag", "tag_cfg", "head_dims", "vocab", "zstats", "linker", "linker_cfg", *EARLY_KEYS,
                                             "opt", "step", "cycle", "rng", "created"))
    return nemo, tp, int(ck.get("step") or 0), extra


def mini_moon(a, out):
    """arc_mini_asr.pt -> moonshine-streaming-tiny/ (HF naming, libarc arc_moon reads model.safetensors)"""
    import torch
    from safetensors.torch import save_file
    asr = torch.load(os.path.join(a.split, "arc_mini_asr.pt"), map_location="cpu", weights_only=False)
    dt = torch.float16 if a.moon_dtype == "f16" else torch.float32
    sd = {}
    for k, v in asr["enc"].items():
        sd[f"model.encoder.{k}"] = v
    for k, v in asr["dec"].items():
        sd[f"model.decoder.{k}"] = v
    sd["proj_out.weight"] = asr["proj_out"]["weight"]
    sd = {k: v.to(dt).contiguous() for k, v in sd.items() if "rotary" not in k and "inv_freq" not in k}
    d = os.path.join(out, "asr", "moonshine")
    os.makedirs(d, exist_ok=True)
    save_file(sd, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
    cfg = dict(asr["config"]["model"])
    cfg["tie_word_embeddings"] = False
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)
    tm = os.path.join(a.template, "moonshine-streaming-tiny")   # non-weight files of the upstream folder
    for f in ("generation_config.json", "LICENSE", "processor_config.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(tm, f), os.path.join(d, f))
    open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8").write(asr["tokenizer_json"])
    open(os.path.join(d, "ORIGIN.md"), "w").write(
        "Fine-tuned from https://huggingface.co/moonshine-ai/moonshine-streaming-tiny, MIT License (Useful Sensors, Inc. "
        "(dba Moonshine AI)); the licence and copyright notice are retained (LICENSE). Modified weights: 1step Arc Mini "
        f"({a.tag}): encoder and decoder jointly fine-tuned by Whissle Inc. on the Arc Transcriber v2 data (nothing frozen); "
        f"untied output layer (proj_out.weight); stored as {'float16' if a.moon_dtype == 'f16' else 'float32'}. "
        "Architecture, sliding-window attention and 240 ms lookahead unchanged. Tokenizer: Moonshine's 32k BPE "
        "(vocabulary and ids unchanged).\n")
    return sum(v.numel() for v in sd.values())


def mini_hindi(a, out, step):
    """the Hindi head -> hindi/ (bridge fp32 + 8-bit step graph), as the earlier 1step Arc Mini exports"""
    import torch
    sys.path.insert(0, TOOLS)
    from at2_hindi_model import BOS, EOS, PAD, UNK, BridgeGraph, HindiHead, StepGraph
    hp = os.path.join(a.split, "arc_mini_aed_hindi.pt")
    ck = torch.load(hp, map_location="cpu", weights_only=False, mmap=True)
    d = os.path.join(out, "hindi")
    os.makedirs(d, exist_ok=True)
    head = HindiHead(ck["hindi_cfg"])
    miss, unexp = head.load_state_dict({k: v.float() for k, v in ck["hindi"].items()}, strict=False)
    assert not miss and not unexp, (miss[:5], unexp[:5])
    head.eval()
    cfg = head.cfg
    dc = cfg["decoder"]
    nL, H, dh, dt = dc["layers"], dc["heads"], dc["d"] // dc["heads"], cfg.get("d_trunk", 512)
    hv = json.load(open(a.hindi_vocab, encoding="utf-8"))
    V, special = len(hv["pieces"]), hv["special"]
    assert V == dc["vocab"], (V, dc["vocab"])
    shutil.copy(a.hindi_vocab, os.path.join(d, "hindi_vocab.json"))
    with torch.no_grad():
        W, L, T = 3, 5, 9
        args = (torch.randn(1, dt), torch.randn(1, W, dt), torch.randint(0, 1024, (1, L)), torch.tensor([[0, 0, 1, 2, -1]]),
                torch.randn(1, T, dt), torch.tensor([[True] * 7 + [False] * 2]))
        torch.onnx.export(BridgeGraph(head), args, os.path.join(d, "hindi_bridge.onnx"), opset_version=17, dynamo=False,
                          input_names=["cls", "words", "pieces", "piece_word", "audio", "audio_mask"],
                          output_names=["mem_k", "mem_v", "mem_bias"],
                          dynamic_axes={"cls": {0: "B"}, "words": {0: "B", 1: "W"}, "pieces": {0: "B", 1: "L"},
                                        "piece_word": {0: "B", 1: "L"}, "audio": {0: "B", 1: "T"}, "audio_mask": {0: "B", 1: "T"},
                                        "mem_k": {1: "B", 3: "M"}, "mem_v": {1: "B", 3: "M"}, "mem_bias": {0: "B", 1: "M"}})
        N, P, M = 2, 3, 7
        args = (torch.randint(5, V, (N, 1)), torch.tensor([3]), torch.randn(nL, N, H, P, dh), torch.randn(nL, N, H, P, dh),
                torch.randn(nL, 1, H, M, dh), torch.randn(nL, 1, H, M, dh), torch.zeros(1, M))
        torch.onnx.export(StepGraph(head), args, os.path.join(d, "hindi_step.onnx"), opset_version=17, dynamo=False,
                          input_names=["ids", "t", "self_k", "self_v", "mem_k", "mem_v", "mem_bias"],
                          output_names=["logp", "self_k_out", "self_v_out"],
                          dynamic_axes={"ids": {0: "N"}, "self_k": {1: "N", 3: "P"}, "self_v": {1: "N", 3: "P"},
                                        "mem_k": {1: "B", 3: "M"}, "mem_v": {1: "B", 3: "M"}, "mem_bias": {0: "B", 1: "M"},
                                        "logp": {0: "N"}, "self_k_out": {1: "N", 3: "P1"}, "self_v_out": {1: "N", 3: "P1"}})
    json.dump(dict(kind="arc_transcriber_v2_hindi", source=f"1step Arc Mini {a.tag} step {step}", ckpt_sha256=sha256(hp),
                   vocab_sha=cfg.get("vocab_sha"), d_trunk=dt, d=dc["d"], layers=nL, heads=H, head_dim=dh, vocab=V,
                   n_tok=cfg["n_tok"], pool=cfg.get("pool", 4), bridge_layers=cfg.get("bridge_layers", 4),
                   max_pos=dc.get("max_pos", 256), bos=BOS, pad=PAD, eos=EOS, unk=UNK, lang_tok=cfg.get("lang_tok", 4),
                   special=special, decode=dict(max_len=160, len_ratio=3.0, len_add=10, min_words=4, beam=4, len_pen=1.0,
                                                no_repeat_ngram=3),
                   pieces="per-word SentencePiece re-tokenisation of the ASR words (the TagLayer's pieces_for), pad = n_tok"),
              open(os.path.join(d, "hindi_config.json"), "w"), indent=1)
    # 8-bit weights of the step graph (MatMulNBits, symmetric, blocks of 32), as the 1step Arc Large release; needs
    # onnxruntime >= 1.22 (+ onnx_ir), possibly in another Python (--ort-python)
    q = ("import onnx, sys\n"
         "from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer\n"
         "d = sys.argv[1]\n"
         "qc = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8, accuracy_level=4)\n"
         "m = MatMulNBitsQuantizer(onnx.load(d + '/hindi_step.onnx'), block_size=32, is_symmetric=True, accuracy_level=4, algo_config=qc)\n"
         "m.process()\n"
         "onnx.save(m.model.model, d + '/hindi_step.int8.onnx')\n")
    run([a.ort_python or sys.executable, "-c", q, d])
    os.remove(os.path.join(d, "hindi_step.onnx"))


def write_card(out, a, kind, step, val, quality):
    if a.card:
        shutil.copyfile(a.card, os.path.join(out, "MODEL_CARD.md"))
        return
    name = "1step Arc Full" if kind == "full" else "1step Arc Mini"
    g = (val or {}).get("guard") or {}
    lines = [f"# {name} ({a.tag})", "",
             f"Checkpoint step {step}. Runtime: libarc >= {a.min_libarc} (`arc_at2_open` / `arc_at2_transcribe` / "
             "`arc_at2_stream_*`, the same calls as 1step Arc Large).", ""]
    if g:
        lines += [f"Trainer dev check (VAL {val.get('step')}): mean WER {g.get('wer_mean')}.", ""]
    if quality:
        lines += ["| head | dev metric | value |", "|---|---|---|"]
        for h in sorted(quality):
            lines.append(f"| {h} | {quality[h]['metric']} | {quality[h]['value']} |")
        lines.append("")
    if not a.calibration:
        lines += ["The probabilities are not calibrated and the decision thresholds are a fixed 0.5: the values above rank or "
                  "argmax raw scores and say nothing about how often a shown probability is right.", ""]
    lines += ["Dev numbers are from the trainer's own dev sets (not public benchmarks, not the frozen test split).",
              "English speech. Speech-stutter and far-field heads are research signals, not diagnoses or measurements.",
              "Licence: CC BY-NC 4.0 + Whissle terms (see NOTICE)."]
    open(os.path.join(out, "MODEL_CARD.md"), "w").write("\n".join(lines) + "\n")


def finish(out, a, kind, step, src, quality, params):
    json.dump(src, open(os.path.join(out, "export_source.json"), "w"), indent=1)
    files = []
    for root, _, fs in os.walk(out):
        for f in sorted(fs):
            p = os.path.join(root, f)
            r = os.path.relpath(p, out)
            if r in ("MANIFEST.json", "SHA256SUMS") or os.path.basename(r).startswith("."):
                continue
            s1, s2 = sha256(p), sha256(p)
            assert s1 == s2, f"{r}: two reads disagree"
            files.append(dict(path=r, bytes=os.path.getsize(p), sha256=s1))
    files.sort(key=lambda x: x["path"])
    name = "1step Arc Full" if kind == "full" else "1step Arc Mini"
    man = dict(name=f"{name} ({a.tag}, step {step})", model_version=a.model_version, checkpoint=a.tag, min_libarc=a.min_libarc,
               layout=("libarc arc_at2_open(dir): asr/ (ONNX Runtime, fp32), tags/ (libarc C, tag layer + names linker)"
                       if kind == "full" else
                       "libarc arc_at2_open(dir): asr/ (Moonshine transcript model, libarc C, no ONNX Runtime), tags/ (libarc C, "
                       "tag layer on the encoder's 80 ms frames), hindi/ (ONNX Runtime)"),
               provenance=src, params=params, head_quality=quality, total_bytes=sum(f["bytes"] for f in files), files=files)
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for x in files + [dict(path="MANIFEST.json", sha256=sha256(os.path.join(out, "MANIFEST.json")))]:
            f.write(f"{x['sha256']}  {x['path']}\n")
    print("RELEASE_OK", out, man["total_bytes"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backbone", required=True, choices=["full", "mini"])
    ap.add_argument("--tag", required=True, help="candidate name, e.g. v6b-8271")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="", help="full: the training checkpoint")
    ap.add_argument("--snap", default="", help="full: a trainer snapshot folder (asr.nemo, tag.pt, step.json), instead of --ckpt")
    ap.add_argument("--ckpt-origin", default="", help="where the checkpoint came from (host:path), for export_source.json")
    ap.add_argument("--base-nemo", default="", help="full: a .nemo of the same architecture / vocabulary")
    ap.add_argument("--att", nargs="+", default=["70,13", "70,6", "70,1"])
    ap.add_argument("--default-att", default="70,13")
    ap.add_argument("--split", default="", help="mini (or full): folder with the split checkpoint files")
    ap.add_argument("--template", default=os.path.join(HERE, "mini_template"),
                    help="mini: transcript settings (config.json), the Moonshine folder's non-weight files, the word-channel "
                         "tokenizer and LICENSE (default: release/small/mini_template)")
    ap.add_argument("--tok", default="", help="mini: word-channel tokenizer (default: TEMPLATE/tags/tokenizer.model)")
    ap.add_argument("--moon-dtype", default="f16", choices=["f16", "f32"])
    ap.add_argument("--hindi-vocab", default="")
    ap.add_argument("--no-hindi", action="store_true")
    ap.add_argument("--ort-python", default="", help="a Python with onnxruntime >= 1.22 for the 8-bit Hindi graph")
    ap.add_argument("--val", default="", help="the trainer's VAL_<step>.json (head_quality.json, model card)")
    ap.add_argument("--card", default="", help="a finished MODEL_CARD.md to ship instead of the generated table of dev metrics")
    ap.add_argument("--calibration", default="", help="calibration.json fitted for THIS checkpoint (tools/at2_calibrate.py)")
    ap.add_argument("--model-version", default="2.0.0",
                    help="the model's version in MANIFEST.json (1step Arc Full / Mini 2.x = the libarc arc_at2 generation, "
                         "as 1step Arc Large 2.1); the checkpoint is recorded separately (checkpoint)")
    ap.add_argument("--work", default="")
    ap.add_argument("--restamp", action="store_true",
                    help="only set model_version (and checkpoint = --tag) in the existing --out folder's MANIFEST.json and "
                         "rewrite its SHA256SUMS line; no other file changes")
    a = ap.parse_args()
    if a.restamp:
        out = os.path.abspath(a.out)
        mp = os.path.join(out, "MANIFEST.json")
        man = json.load(open(mp))
        man["model_version"] = a.model_version
        man = {k: man[k] for k in ("name", "model_version")} | {"checkpoint": a.tag} | {k: v for k, v in man.items() if k not in ("name", "model_version", "checkpoint")}
        json.dump(man, open(mp, "w"), indent=1)
        sp = os.path.join(out, "SHA256SUMS")
        lines = [l for l in open(sp) if not l.rstrip().endswith("  MANIFEST.json")]
        lines.append(f"{sha256(mp)}  MANIFEST.json\n")
        open(sp, "w").write("".join(lines))
        print("RESTAMP_OK", out, a.model_version, a.tag)
        return
    a.min_libarc = MIN_LIBARC
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"{out} exists and is not empty")
    os.makedirs(out, exist_ok=True)
    work = a.work or os.path.join(os.path.dirname(out), f".work_{os.path.basename(out)}")
    os.makedirs(work, exist_ok=True)
    val = json.load(open(a.val)) if a.val else None
    quality = head_quality(val) if val else {}
    py = sys.executable
    t0 = time.time()
    if a.backbone == "full":
        if a.snap:
            nemo, tp = os.path.join(a.snap, "asr.nemo"), os.path.join(a.snap, "tag.pt")
            step, extra, ck_sha = int(json.load(open(os.path.join(a.snap, "step.json")))["step"]), [], None
        elif a.split:
            nemo, tp = os.path.join(a.split, "arc_full_asr.nemo"), os.path.join(a.split, "arc_full_tag.pt")
            exp = json.load(open(os.path.join(a.split, "export.json")))
            step, extra, ck_sha = int(exp["step"]), exp.get("not_exported", []), exp.get("ckpt_sha256")
        else:
            assert a.ckpt and a.base_nemo, "--snap, --split, or --ckpt and --base-nemo are needed"
            nemo, tp, step, extra = full_split(a, work)
            ck_sha = sha256(a.ckpt)
        import torch
        tk = torch.load(tp, map_location="cpu", weights_only=False, mmap=True)
        assert int(tk.get("step") or 0) == step, (tk.get("step"), step)
        early = sorted({q for k in ("ev_tap_cfg", "head_pool_cfg") for q in (tk.get(k) or {}).get("taps", [])})
        del tk
        if early:
            a.min_libarc = MIN_LIBARC_EARLY
        run([py, os.path.join(TOOLS, "export_at2_asr.py"), "--nemo", nemo, "--out", os.path.join(out, "asr"),
             *(["--early", *map(str, early)] if early else []), "--att", *a.att, "--default_att", a.default_att, "--work", os.path.join(work, "onnx")])
        run([py, os.path.join(TOOLS, "export_at2_tags.py"), "--tag", tp, "--asr", nemo, "--out", os.path.join(out, "tags"),
             "--bag-f16", "--drop-vertical",
             "--asr-desc", f"1step Arc Full {a.tag}: cache-aware streaming FastConformer (115M), fine-tuned"])
        notice = NOTICE_FULL.format(tag=a.tag)
        src = dict(backbone="full", tag=a.tag, step=step, ckpt=a.ckpt_origin or a.ckpt or a.snap, ckpt_sha256=ck_sha,
                   early_layers=early, base_nemo_sha256=sha256(a.base_nemo) if a.base_nemo else None, asr_nemo_sha256=sha256(nemo),
                   tag_pt_sha256=sha256(tp), not_exported=dict(checkpoint_parts=extra, heads=["ent_x", "ent_n"]),
                   tools=dict(asr="c/tools/export_at2_asr.py " + (f"--early {' '.join(map(str, early))} " if early else "") + "--att " + " ".join(a.att),
                              tags="c/tools/export_at2_tags.py --bag-f16 --drop-vertical"))
        params = None
    else:
        assert a.split and a.template, "--split and --template are needed"
        exp = json.load(open(os.path.join(a.split, "export.json")))
        step = int(exp["step"])
        # asr/: the transcript model (libarc arc_create_ex ARC_TRANSCRIPT_ONLY): config.json = the engine's transcript and
        # alignment settings + the format arc_at2_open looks for; moonshine/ = the fine-tuned Moonshine-streaming-tiny
        tc = json.load(open(os.path.join(a.template, "config.json")))
        os.makedirs(os.path.join(out, "asr"), exist_ok=True)
        json.dump(dict(format="arc-at2-asr-moonshine", version=1, model=f"1step Arc Mini {a.tag} (step {step})",
                       encoder=dict(subfolder="moonshine", frame_s=0.02, tag_frames="mean + max over 4 frames = 640-d at 80 ms"),
                       transcription=tc["transcription"], alignment=tc["alignment"]),
                  open(os.path.join(out, "asr", "config.json"), "w"), indent=1)
        n_moon = mini_moon(a, out)
        tp = os.path.join(a.split, "arc_mini_aed_tag.pt")
        tok = a.tok or os.path.join(a.template, "tags", "tokenizer.model")
        run([py, os.path.join(TOOLS, "export_at2_tags.py"), "--tag", tp, "--tok", tok, "--out", os.path.join(out, "tags"),
             "--no-linker", "--drop-vertical",
             "--asr-desc", f"1step Arc Mini {a.tag}: Moonshine-streaming-tiny encoder, 20 ms frames pooled 4x (mean, max) "
                           "= 640-d at 80 ms (arc_encode_frames80)"])
        hindi = not a.no_hindi and os.path.exists(os.path.join(a.split, "arc_mini_aed_hindi.pt"))
        if hindi:
            assert a.hindi_vocab, "--hindi-vocab (1step Arc Large hindi/hindi_vocab.json) is needed for the Hindi line"
            mini_hindi(a, out, step)
        notice = NOTICE_MINI.format(tag=a.tag, hindi=NOTICE_HINDI if hindi else "")
        src = dict(backbone="mini", tag=a.tag, step=step, ckpt=a.ckpt_origin or exp.get("ckpt"), ckpt_sha256=exp.get("ckpt_sha256"),
                   split_files={f: sha256(os.path.join(a.split, f)) for f in sorted(os.listdir(a.split)) if f.endswith(".pt")},
                   template=os.path.abspath(a.template), moon_dtype=a.moon_dtype, hindi=hindi,
                   not_exported=dict(heads=["ent_x", "ent_n", "enh (voice isolation: waveform mask, no libarc runtime)"],
                                     linker="names linker not shipped (on-device; tags/tags.json linker.shipped = false)"),
                   tools=dict(tags="c/tools/export_at2_tags.py --no-linker --drop-vertical",
                              moon="release/small/build_small_release.py mini_moon",
                              hindi="release/small/build_small_release.py mini_hindi (8-bit step graph)"))
        params = dict(moonshine=n_moon, asr_parts=exp.get("asr_parts"), tag=exp.get("params_exact", {}).get("tag"))
    if quality:
        json.dump(dict(step=(val or {}).get("step"), wer_mean=((val or {}).get("guard") or {}).get("wer_mean"),
                       calibrated=bool(a.calibration), note="trainer dev metrics of the raw scores (rank / argmax); "
                       + ("calibration.json holds the calibrated thresholds" if a.calibration else
                          "no head is calibrated: probabilities are raw and thresholds are a fixed 0.5"), heads=quality),
                  open(os.path.join(out, "tags", "head_quality.json"), "w"), indent=1)
    if a.calibration:
        shutil.copy(a.calibration, os.path.join(out, "calibration.json"))
    src["val"] = dict(file=os.path.basename(a.val), step=(val or {}).get("step")) if val else None
    src["calibration"] = "calibration.json (fitted on dev only for this checkpoint)" if a.calibration else \
        "none: raw probabilities, fixed 0.5 thresholds (heads changed since the last calibrated bundle; refit with c/tools/at2_calibrate.py)"
    src["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    src["build_s"] = round(time.time() - t0, 1)
    open(os.path.join(out, "NOTICE"), "w").write(notice)
    shutil.copy(os.path.join(HERE, "mini_template", "LICENSE"), os.path.join(out, "LICENSE"))
    write_card(out, a, a.backbone, step, val, quality)
    finish(out, a, a.backbone, step, src, quality, params)
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
