#!/usr/bin/env python3
"""Export the Arc Transcriber v2 Hindi head to ONNX for libarc (inference only; the weights stay out of git).

  python export_at2_hindi.py --ckpt final_tag.pt --pack <hindi pack dir> --out <model>/hindi [--int8]

Writes into --out:
  hindi_bridge.onnx          cls [1,512], words [1,W,512], pieces [1,L] i64, piece_word [1,L] i64, audio [1,T,512],
                             audio_mask [1,T] bool -> mem_k, mem_v [12,1,16,M,64], mem_bias [1,M]   (M = L + 1 + ceil(T/4))
  hindi_step.onnx            ids [N,1] i64, t [1] i64, self_k, self_v [12,N,16,P,64], mem_k, mem_v, mem_bias
                             -> logp [N,10948] (log-softmax), self_k_out, self_v_out [12,N,16,P+1,64]
  hindi_step.int8.onnx       the same with 8-bit weights (weight-only, blocks of 32), with --int8
  hindi_vocab.json           pruned target id -> NLLB piece, special flags (decode: pieces joined, U+2581 = space)
  hindi_config.json          dims, special ids, decoding defaults

Inputs come from the checkpoint (`hindi`, `hindi_cfg`: bridge + every decoder tensor) and the Hindi pack
(vocab_map.npy, tok/tokenizer.json: the NLLB-200 tokenizer). The step graph's past may have P = 0 (first step).
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, hashlib, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from at2_hindi_model import BOS, EOS, PAD, UNK, BridgeGraph, HindiHead, StepGraph  # noqa: E402


def export_vocab(pack, out):
    vmap = np.load(f"{pack}/vocab_map.npy")
    t = json.load(open(f"{pack}/tok/tokenizer.json", encoding="utf-8"))
    inv = {i: p for p, i in t["model"]["vocab"].items()}
    added = {a["id"]: a for a in t.get("added_tokens", [])}
    pieces, special = [], []
    for i, o in enumerate(vmap.tolist()):
        if o in added:
            pieces.append(added[o]["content"])
            if added[o].get("special"):
                special.append(i)
        else:
            pieces.append(inv[o])
    dec = t.get("decoder") or {}
    assert dec.get("type") == "Metaspace" and dec.get("replacement") == "▁", dec
    json.dump(dict(source="NLLB-200 tokenizer (facebook/nllb-200-distilled-600M), pruned to the Hindi targets' ids",
                   decoder="metaspace", replacement="▁", pieces=pieces, special=special, nllb_id=vmap.tolist()),
              open(f"{out}/hindi_vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    return len(pieces), special


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--opset", type=int, default=17)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    head = HindiHead.from_checkpoint(A.ckpt)
    cfg = head.cfg
    dc = cfg["decoder"]
    nL, H, dh, dt = dc["layers"], dc["heads"], dc["d"] // dc["heads"], cfg.get("d_trunk", 512)
    V, special = export_vocab(A.pack, A.out)
    assert V == dc["vocab"], (V, dc["vocab"])

    with torch.no_grad():
        W, L, T = 3, 5, 9
        args = (torch.randn(1, dt), torch.randn(1, W, dt), torch.randint(0, 1024, (1, L)),
                torch.tensor([[0, 0, 1, 2, -1]]), torch.randn(1, T, dt), torch.tensor([[True] * 7 + [False] * 2]))
        torch.onnx.export(BridgeGraph(head), args, f"{A.out}/hindi_bridge.onnx", opset_version=A.opset, dynamo=False,
                          input_names=["cls", "words", "pieces", "piece_word", "audio", "audio_mask"],
                          output_names=["mem_k", "mem_v", "mem_bias"],
                          dynamic_axes={"cls": {0: "B"}, "words": {0: "B", 1: "W"}, "pieces": {0: "B", 1: "L"},
                                        "piece_word": {0: "B", 1: "L"}, "audio": {0: "B", 1: "T"},
                                        "audio_mask": {0: "B", 1: "T"}, "mem_k": {1: "B", 3: "M"},
                                        "mem_v": {1: "B", 3: "M"}, "mem_bias": {0: "B", 1: "M"}})
        N, P, M = 2, 3, 7
        args = (torch.randint(5, V, (N, 1)), torch.tensor([3]), torch.randn(nL, N, H, P, dh), torch.randn(nL, N, H, P, dh),
                torch.randn(nL, 1, H, M, dh), torch.randn(nL, 1, H, M, dh), torch.zeros(1, M))
        torch.onnx.export(StepGraph(head), args, f"{A.out}/hindi_step.onnx", opset_version=A.opset, dynamo=False,
                          input_names=["ids", "t", "self_k", "self_v", "mem_k", "mem_v", "mem_bias"],
                          output_names=["logp", "self_k_out", "self_v_out"],
                          dynamic_axes={"ids": {0: "N"}, "self_k": {1: "N", 3: "P"}, "self_v": {1: "N", 3: "P"},
                                        "mem_k": {1: "B", 3: "M"}, "mem_v": {1: "B", 3: "M"}, "mem_bias": {0: "B", 1: "M"},
                                        "logp": {0: "N"}, "self_k_out": {1: "N", 3: "P1"}, "self_v_out": {1: "N", 3: "P1"}})
    if A.int8:
        # weight-only 8-bit (MatMulNBits, symmetric, blocks of 32, int8 compute): chrF++ as fp32 on the test set, 2.5x
        # faster. Dynamic int8 (activations quantised per tensor) lost 2.5-4 chrF++ and is not used.
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
        qc = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8, accuracy_level=4)
        q = MatMulNBitsQuantizer(onnx.load(f"{A.out}/hindi_step.onnx"), block_size=32, is_symmetric=True, accuracy_level=4,
                                 algo_config=qc)
        q.process()
        onnx.save(q.model.model, f"{A.out}/hindi_step.int8.onnx")
    sha = hashlib.sha256(open(A.ckpt, "rb").read()).hexdigest()
    json.dump(dict(kind="arc_transcriber_v2_hindi", ckpt_sha256=sha, vocab_sha=cfg.get("vocab_sha"),
                   d_trunk=dt, d=dc["d"], layers=nL, heads=H, head_dim=dh, vocab=V, n_tok=cfg["n_tok"],
                   pool=cfg.get("pool", 4), bridge_layers=cfg.get("bridge_layers", 4), max_pos=dc.get("max_pos", 256),
                   bos=BOS, pad=PAD, eos=EOS, unk=UNK, lang_tok=cfg.get("lang_tok", 4), special=special,
                   decode=dict(max_len=160, len_ratio=3.0, len_add=10, min_words=4, beam=4, len_pen=1.0,
                               no_repeat_ngram=3),
                   pieces="per-word SentencePiece re-tokenisation of the ASR words (the TagLayer's pieces_for), pad = n_tok"),
              open(f"{A.out}/hindi_config.json", "w"), indent=1)
    for f in sorted(os.listdir(A.out)):
        print(f"{f:28s} {os.path.getsize(f'{A.out}/{f}') / 1e6:9.1f} MB")


if __name__ == "__main__":
    main()
