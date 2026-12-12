#!/usr/bin/env python3
"""ONNX Runtime streaming loop of the exported Arc Transcriber v2 ASR against the PyTorch reference
(tools/dump_at2_asr.py), in Python: the same chunking libarc does, the encoder graphs, greedy RNNT on decoder.onnx /
joint_enc.onnx / joint_net.onnx.

    python c/tools/compare_at2_asr.py ASR_DIR REF_DIR --att 70,1 [--threads 4] [--nemo final_asr.nemo --chunks 3]

Per clip (on the reference's own log-mel frames, so only the networks are compared): encoder output max abs diff and
cosine, greedy pieces identical, transcript identical. --nemo: also run NeMo's cache_aware_stream_step next to ONNX
Runtime on the first --chunks clips and compare every chunk's output and the three cache tensors.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, glob, json, os, time

import numpy as np


def chunks(F, first, shift, pre_n, sampling):
    """(idx, n new frames, pre frames) as libarc / NeMo's CacheAwareStreamingAudioBuffer cut them"""
    idx = 0
    while idx < F:
        f = idx == 0
        size = first if f else shift
        nn = min(size, F - idx)
        if nn < sampling[0 if f else 1]:
            return
        yield idx, nn, 0 if f else pre_n, f
        idx += size


class Ort:
    def __init__(self, d, att, threads):
        import onnxruntime as ort
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        lk = self.cfg["lookaheads"][att]
        self.lk = lk
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so1 = ort.SessionOptions()
        so1.intra_op_num_threads = 1
        p = ["CPUExecutionProvider"]
        self.enc0 = ort.InferenceSession(os.path.join(d, lk["first_chunk_graph"]), so, providers=p)
        self.enc = ort.InferenceSession(os.path.join(d, lk["graph"]), so, providers=p)
        self.dec = ort.InferenceSession(os.path.join(d, "decoder.onnx"), so1, providers=p)
        self.jenc = ort.InferenceSession(os.path.join(d, "joint_enc.onnx"), so1, providers=p)
        self.jnet = ort.InferenceSession(os.path.join(d, "joint_net.onnx"), so1, providers=p)
        c = self.cfg
        self.L, self.D, self.C, self.K = c["n_layers"], c["d_model"], c["last_channel_cache_size"], c["conv_cache"]

    def init_cache(self):
        return (np.zeros((1, self.L, self.C, self.D), np.float32), np.zeros((1, self.L, self.D, self.K), np.float32),
                np.zeros((1,), np.int64))

    def chunk(self, first, x, cache):
        """x [n, n_mels] -> (H [k, D], cache')"""
        s = self.enc0 if first else self.enc
        o = s.run(None, {"audio_signal": x.T[None].astype(np.float32), "length": np.array([x.shape[0]], np.int64),
                         "cache_last_channel": cache[0], "cache_last_time": cache[1], "cache_last_channel_len": cache[2]})
        k = int(o[1][0])
        return o[0][0, :, :k].T, (o[2], o[3], o[4])

    def stream(self, mel):
        c = self.cfg
        cache = self.init_cache()
        Hs = []
        for idx, nn, pre_n, f in chunks(mel.shape[0], self.lk["first_chunk_frames"], self.lk["shift_size_frames"],
                                        self.lk["pre_encode_cache_size"], c["sampling_frames"]):
            pre = mel[max(0, idx - pre_n):idx]
            if pre.shape[0] < pre_n:
                pre = np.concatenate([np.zeros((pre_n - pre.shape[0], mel.shape[1]), np.float32), pre])
            H, cache = self.chunk(f, np.concatenate([pre, mel[idx:idx + nn]]), cache)
            Hs.append(H)
        return np.concatenate(Hs) if Hs else np.zeros((0, self.D), np.float32)

    def greedy(self, H):
        c = self.cfg
        blank, L, P = c["blank_id"], c["pred_rnn_layers"], c["pred_hidden"]
        f = self.jenc.run(None, {"enc": H[None].astype(np.float32)})[0][0]
        h = np.zeros((L, 1, P), np.float32); cc = np.zeros((L, 1, P), np.float32)
        g, h, cc = self.dec.run(None, {"y": np.array([[blank]], np.int64), "h": h, "c": cc})
        ids, frames = [], []
        for t in range(f.shape[0]):
            for _ in range(c["max_symbols_per_frame"]):
                lg = self.jnet.run(None, {"f": f[t:t + 1], "g": g})[0][0]
                k = int(lg.argmax())
                if k == blank:
                    break
                ids.append(k); frames.append(t)
                g, h, cc = self.dec.run(None, {"y": np.array([[k]], np.int64), "h": h, "c": cc})
        return ids, frames


def stat(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.abs(a - b).max()) if a.size else 0.0, float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asr"); ap.add_argument("ref"); ap.add_argument("--att", default="70,1"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--nemo", default=""); ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--out", default="")
    a = ap.parse_args()
    o = Ort(a.asr, a.att, a.threads)
    pieces = [l.rsplit(" ", 1)[0] for l in open(os.path.join(a.asr, "tokens.txt"), encoding="utf-8")]
    rows = [json.loads(l) for l in open(os.path.join(a.ref, "asr_ref.jsonl"), encoding="utf-8")]
    res, n_same, n_text, worst, wcos, t_enc, aud = [], 0, 0, 0.0, 1.0, 0.0, 0.0
    for r in rows:
        z = np.load(os.path.join(a.ref, r["uid"] + ".npz"))
        t0 = time.time()
        H = o.stream(z["mel"])
        t_enc += time.time() - t0
        aud += (z["mel"].shape[0] - 1) * 0.01
        mx, cs = stat(H, z["H"]) if H.shape == z["H"].shape else (float("inf"), 0.0)
        ids, frames = o.greedy(H)
        text = "".join(pieces[i] for i in ids).replace("▁", " ").strip()
        text = " ".join(text.split())
        same = ids == r["ids"] and frames == r["frames"]
        tsame = text == r["text"].strip()
        n_same += same; n_text += tsame; worst = max(worst, mx); wcos = min(wcos, cs)
        res.append(dict(uid=r["uid"], T=H.shape[0], T_ref=z["H"].shape[0], H_maxabs=mx, H_cos=cs, pieces_same=same, text_same=tsame))
        print(f"{r['uid']} T={H.shape[0]}/{z['H'].shape[0]} H_maxabs={mx:.2e} H_cos={cs:.7f} pieces={'same' if same else 'DIFF'} "
              f"text={'same' if tsame else 'DIFF'}", flush=True)
        if not tsame:
            print("   torch:", r["text"], "\n   ort:  ", text)
    summ = dict(att=a.att, clips=len(rows), pieces_same=n_same, text_same=n_text, H_maxabs=worst, H_cos_min=wcos,
                encoder_rtfx=round(aud / max(t_enc, 1e-9), 2), threads=a.threads)
    if a.nemo:
        summ["per_chunk"] = per_chunk(a, o, rows[:a.chunks])
    print(json.dumps(summ))
    if a.out:
        json.dump(dict(summary=summ, clips=res), open(a.out, "w"), indent=1)


def per_chunk(a, o, rows):
    """NeMo cache_aware_stream_step and ONNX Runtime side by side, every chunk: output and caches"""
    import torch
    from nemo.collections.asr.models import ASRModel
    m = ASRModel.restore_from(a.nemo, map_location="cpu").eval()
    m.encoder.set_default_att_context_size([int(x) for x in a.att.split(",")])
    m.encoder.setup_streaming_params()
    drop = m.encoder.streaming_cfg.drop_extra_pre_encoded
    out = dict(chunks=0, out_maxabs=0.0, out_cos_min=1.0, cache_ch_maxabs=0.0, cache_t_maxabs=0.0, cache_len_same=True)
    for r in rows:
        mel = np.load(os.path.join(a.ref, r["uid"] + ".npz"))["mel"]
        clc, clt, clcl = m.encoder.get_initial_cache_state(batch_size=1)
        oc = o.init_cache()
        lk = o.lk
        for idx, nn, pre_n, f in chunks(mel.shape[0], lk["first_chunk_frames"], lk["shift_size_frames"], lk["pre_encode_cache_size"],
                                        o.cfg["sampling_frames"]):
            pre = mel[max(0, idx - pre_n):idx]
            x = np.concatenate([pre, mel[idx:idx + nn]])
            with torch.inference_mode():
                e, el, clc, clt, clcl = m.encoder.cache_aware_stream_step(
                    processed_signal=torch.from_numpy(x.T[None].copy()), processed_signal_length=torch.tensor([x.shape[0]]),
                    cache_last_channel=clc, cache_last_time=clt, cache_last_channel_len=clcl, keep_all_outputs=False,
                    drop_extra_pre_encoded=0 if f else drop)
            Ho, oc = o.chunk(f, x, oc)
            Ht = e[0, :, :int(el[0])].T.numpy()
            mx, cs = stat(Ho, Ht) if Ho.shape == Ht.shape else (float("inf"), 0.0)
            # NeMo keeps caches layer-first [L, B, ...]; the graph's are batch-first [B, L, ...]
            c1 = stat(oc[0][0], clc[:, 0].numpy())[0]
            c2 = stat(oc[1][0], clt[:, 0].numpy())[0]
            out["chunks"] += 1
            out["out_maxabs"] = max(out["out_maxabs"], mx); out["out_cos_min"] = min(out["out_cos_min"], cs)
            out["cache_ch_maxabs"] = max(out["cache_ch_maxabs"], c1); out["cache_t_maxabs"] = max(out["cache_t_maxabs"], c2)
            out["cache_len_same"] &= int(oc[2][0]) == int(clcl[0])
    return out


if __name__ == "__main__":
    main()
