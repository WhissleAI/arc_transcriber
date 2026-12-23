#!/usr/bin/env python3
"""Reference outputs of the Arc Transcriber v2 ASR in PyTorch (NeMo cache-aware streaming), for the libarc parity
checks (tools/compare_at2_asr.py, build/test_at2_asr). See c/docs/at2_contract.md.

    python c/tools/dump_at2_asr.py --nemo final_asr.nemo --manifest refset.jsonl --att 70,1 --out ref_70_1 [--threads 8]

MANIFEST: JSON lines with "uid", "wav" (relative to the manifest's folder), optionally "ref" (reference text).
The stream is NeMo's conformer_stream_step fed the chunks NeMo's CacheAwareStreamingAudioBuffer makes with
pad_and_drop_preencoded=False (re-implemented in chunks() below: that module needs Python 3.11), greedy RNNT, batch 1. Written to OUT:

  asr_ref.jsonl   per clip: uid, text (NeMo's), ids, frames, logp, words (text, p0, p1, start, end), chunks (mel frames
                  in, encoder frames out, per chunk), T, F
  The clip gets tail_pad_s (0.5 s) of silence before streaming, as libarc does (no lost last words); the streamed
  mel is the preprocessor's n // hop valid frames.
  <uid>.npz       mel [F, n_mels] (the stream's front end), H [T, d] (streamed encoder output, chunks concatenated;
                  T includes the padding's frames, T_audio = the offline pass's length covers the clip),
                  H_offline [T', d] (one full-sequence encoder pass with the same attention context, as the PyTorch
                  evaluation feeds the tag layer), ids, frames, logp

                  with --early 2 5: E [T, 2 d] / E_offline, those layers' outputs (0-based) side by side, frame for frame
                  with H (taken by forward hooks, as the trainer's early-layer branches read them)

The greedy pass over the concatenated H (prediction net + joint) must give NeMo's streamed tokens; the script checks.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, json, os, time

import numpy as np
import torch


def greedy(m, H, max_sym):
    """frame-synchronous greedy RNNT on H [T, d]: ids, frames, log p of each emitted piece"""
    dec, joint = m.decoder, m.joint
    blank = dec.blank_idx
    f = joint.enc(H.unsqueeze(0))[0]                       # [T, J]
    ids, frames, logp = [], [], []
    state, y = None, None

    def pred(y, state):
        tgt = None if y is None else torch.tensor([[y]], dtype=torch.long)
        g, st = dec.predict(tgt, state=state, add_sos=False, batch_size=1)
        return joint.pred(g[:, -1]), st                      # [1, J]

    g, st = pred(None, None)
    for t in range(f.shape[0]):
        for _ in range(max_sym):
            lg = joint.joint_net(f[t:t + 1] + g)[0]
            k = int(lg.argmax())
            if k == blank:
                break
            ids.append(k); frames.append(t); logp.append(float(torch.log_softmax(lg, -1)[k]))
            g, st = pred(k, st)
    return ids, frames, logp


def chunks(mel, sc, sampling_frames):
    """mel [1, n_mels, F] -> (chunk [1, n_mels, n], length [1]) as CacheAwareStreamingAudioBuffer(pad_and_drop_preencoded=False)
    yields them: chunk 0 = the first chunk_size[0] frames (no pre-encode cache); then [the previous pre_encode_cache_size[1]
    frames | chunk_size[1] new ones] every shift_size[1]; a last chunk shorter than sampling_frames[1] is dropped"""
    F = mel.shape[-1]
    idx = 0
    while idx < F:
        first = idx == 0
        size = sc.chunk_size[0] if first else sc.chunk_size[1]
        shift = sc.shift_size[0] if first else sc.shift_size[1]
        x = mel[:, :, idx:idx + size]
        sf = sampling_frames[0] if first else sampling_frames[1]
        if x.shape[-1] < sf:
            return
        pre_n = sc.pre_encode_cache_size[0] if first else sc.pre_encode_cache_size[1]
        pre = mel[:, :, max(0, idx - pre_n):idx]
        if pre.shape[-1] < pre_n:
            pre = torch.cat((torch.zeros(1, mel.shape[1], pre_n - pre.shape[-1]), pre), -1)
        added = pre.shape[-1]
        x = torch.cat((pre, x), -1)
        n = min(max(F - idx + added, 0), x.shape[-1])
        idx += shift
        yield x, torch.tensor([n]), idx >= F


def words_of(m, ids, frames):
    pieces = [m.tokenizer.ids_to_tokens([i])[0] for i in ids]
    out = []
    for i, p in enumerate(pieces):
        if p.startswith("▁") or not out:
            out.append(dict(text=p.lstrip("▁"), p0=i, p1=i + 1))
        else:
            out[-1]["text"] += p
            out[-1]["p1"] = i + 1
    out = [w for w in out if w["text"]]
    for w in out:
        w["start"] = round(frames[w["p0"]] * 0.08, 3)
        w["end"] = round((frames[w["p1"] - 1] + 1) * 0.08, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--att", default="70,1"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no_offline", action="store_true")
    ap.add_argument("--offline_only", action="store_true", help="only the full-sequence pass and its greedy transcript")
    ap.add_argument("--tail_pad_s", type=float, default=0.5, help="silence appended before streaming, so the last words' "
                    "frames are encoded with their lookahead and the last (dropped) short chunk holds only silence")
    ap.add_argument("--early", nargs="*", type=int, default=[], help="also dump the outputs of these encoder layers")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import soundfile as sf
    from nemo.collections.asr.models import ASRModel
    m = ASRModel.restore_from(a.nemo, map_location="cpu").eval()
    if hasattr(m, "cur_decoder"):
        m.change_decoding_strategy(decoder_type="rnnt")
    att = [int(x) for x in a.att.split(",")]
    m.encoder.set_default_att_context_size(att)
    m.encoder.setup_streaming_params()
    sc = m.encoder.streaming_cfg
    sampling = m.encoder.pre_encode.get_sampling_frames()
    sampling = sampling if isinstance(sampling, (list, tuple)) else [sampling, sampling]
    fz = m.preprocessor.featurizer
    fz.dither, fz.pad_to = 0.0, 0
    max_sym = int(m.cfg.decoding.greedy.get("max_symbols", 10) or 10)
    os.makedirs(a.out, exist_ok=True)
    root = os.path.dirname(os.path.abspath(a.manifest))
    rows = [json.loads(l) for l in open(a.manifest) if l.strip()]

    rec, cur = {}, {}
    for q in a.early:
        m.encoder.layers[q].register_forward_hook(lambda _m, _i, o, q=q: cur.__setitem__(q, (o[0] if isinstance(o, tuple) else o).detach()))
    orig = m.encoder.cache_aware_stream_step

    def step(*args, **kw):                                  # record each chunk's encoder output
        r = orig(*args, **kw)
        enc, enc_len = r[0], r[1]
        rec["H"].append(enc[0, :, :int(enc_len[0])].T.clone())
        if a.early:
            n_ = int(enc_len[0])
            assert all(cur[q].shape[1] >= n_ for q in a.early), [cur[q].shape for q in a.early]
            rec["E"].append(torch.cat([cur[q][0, :n_] for q in a.early], -1).clone())
        rec["chunks"].append([int(kw["processed_signal"].shape[-1]), int(enc_len[0])])
        return r
    m.encoder.cache_aware_stream_step = step

    fo = open(os.path.join(a.out, "asr_ref.jsonl"), "w")
    n_bad = 0
    t_all = time.time()
    for r in rows:
        w, sr = sf.read(os.path.join(root, r["wav"]), dtype="float32", always_2d=True)
        w = w.mean(1)
        assert sr == 16000, r["wav"]
        rec.update(H=[], E=[], chunks=[])
        wp = np.concatenate([w, np.zeros(int(round(a.tail_pad_s * 16000)), np.float32)])
        with torch.inference_mode():
            M0, ml0 = m.preprocessor(input_signal=torch.from_numpy(w).unsqueeze(0), length=torch.tensor([len(w)]))
            M, ml = m.preprocessor(input_signal=torch.from_numpy(wp).unsqueeze(0), length=torch.tensor([len(wp)]))
        # streamed: the preprocessor's valid frames only (n // hop; not the extra masked frame
        # CacheAwareStreamingAudioBuffer would also feed)
        M = M[:, :, :int(ml[0])]
        mel = M[0].T.clone()                                 # [F, n_mels]
        clc, clt, clcl = m.encoder.get_initial_cache_state(batch_size=1)
        prev_h = prev_out = None
        texts = [""]
        with torch.inference_mode():
            for s, (chunk, clen, last) in enumerate([] if a.offline_only else chunks(M, sc, sampling)):
                prev_out, texts, clc, clt, clcl, prev_h = m.conformer_stream_step(
                    processed_signal=chunk, processed_signal_length=clen, cache_last_channel=clc, cache_last_time=clt,
                    cache_last_channel_len=clcl, keep_all_outputs=last, previous_hypotheses=prev_h,
                    previous_pred_out=prev_out, drop_extra_pre_encoded=0 if s == 0 else m.encoder.streaming_cfg.drop_extra_pre_encoded,
                    return_transcription=True)
            text = texts[0].text if hasattr(texts[0], "text") else str(texts[0])
            nemo_ids = [int(x) for x in prev_h[0].y_sequence] if prev_h and prev_h[0] is not None else []
            H = torch.cat(rec["H"], 0) if rec["H"] else torch.zeros(0, m.encoder.d_model)
            ids, frames, logp = greedy(m, H, max_sym)
            Hoff, off, Eoff = None, None, None
            if not a.no_offline:                             # the evaluation's offline pass: unpadded, length n // hop
                Ho, ol = m.encoder(audio_signal=M0, length=ml0)
                Ho = Ho[0, :, :int(ol[0])].T.contiguous()
                if a.early:
                    Eoff = torch.cat([cur[q][0, :Ho.shape[0]] for q in a.early], -1).clone().numpy()
                Hoff = Ho.numpy()
                oi, of, _ = greedy(m, Ho, max_sym)
                off = dict(text=" ".join(x["text"] for x in words_of(m, oi, of)), ids=oi, frames=of)
        same = ids == nemo_ids or a.offline_only
        n_bad += not same
        ws = words_of(m, ids, frames)
        if not a.offline_only and " ".join(x["text"] for x in ws) != text.strip():
            print("WARN word join differs", r["uid"], flush=True)
        out = dict(uid=r["uid"], att=att, text=text, ref=r.get("ref", ""), ids=ids, frames=frames, logp=[round(x, 5) for x in logp],
                   words=ws, chunks=rec["chunks"], T=int(H.shape[0]), F=int(mel.shape[0]), greedy_matches_nemo=same,
                   n_samples=len(w), tail_pad_s=a.tail_pad_s, T_audio=None if Hoff is None else int(Hoff.shape[0]),
                   text_offline=None if off is None else off["text"], ids_offline=None if off is None else off["ids"])
        fo.write(json.dumps(out, ensure_ascii=False) + "\n"); fo.flush()
        z = dict(mel=np.ascontiguousarray(mel.numpy(), np.float32), H=np.ascontiguousarray(H.numpy(), np.float32), ids=np.asarray(ids, np.int32),
                 frames=np.asarray(frames, np.int32), logp=np.asarray(logp, np.float32))
        if a.early and rec["E"]:
            z["E"] = np.ascontiguousarray(torch.cat(rec["E"], 0).numpy(), np.float32)
        if Eoff is not None:
            z["E_offline"] = np.ascontiguousarray(Eoff, np.float32)
        if Hoff is not None:
            z["H_offline"] = np.ascontiguousarray(Hoff, np.float32)
        np.savez(os.path.join(a.out, r["uid"] + ".npz"), **z)
        print(r["uid"], "T", H.shape[0], "chunks", len(rec["chunks"]), "greedy==nemo" if same else "GREEDY DIFFERS", text[:60], flush=True)
    fo.close()
    print(json.dumps(dict(n=len(rows), greedy_mismatch=n_bad, seconds=round(time.time() - t_all, 1))))


if __name__ == "__main__":
    main()
