#!/usr/bin/env python3
"""Export the Arc Transcriber v2 ASR (a NeMo cache-aware streaming FastConformer RNNT checkpoint) to the ONNX folder
libarc runs (see c/docs/at2_contract.md).

    python c/tools/export_at2_asr.py --nemo final_asr.nemo --out MODELS/at2/asr [--att 70,1 70,6] [--early 2 5] [--work DIR]

Writes OUT/:
  encoder_first_<L>.onnx, encoder_<L>.onnx   per lookahead L (e.g. 70_1): the first streaming chunk (no pre-encode cache)
                                             and the later chunks; all graphs point into ONE encoder.weights
  encoder.weights                            every large encoder initializer, written once
  decoder.onnx      prediction net step      y [B,1] i64, h, c [layers,B,H] -> g [B,J] (joint.pred applied), h_out, c_out
  joint_enc.onnx    joint encoder projection enc [B,T,D] -> f [B,T,J]
  joint_net.onnx    joint output             f [N,J], g [N,J] -> logits [N,V+1] (no softmax)
  frontend.npz      window [400], fb [n_mels,257] from the NeMo preprocessor
  tokens.txt, tokenizer.model, config.json
  With --early 2 5, every encoder graph also returns the outputs of those layers (0-based) as layer_2, layer_5 [1, T, D]
  (frame t = frame t of `outputs`), and config.json names them under "early_layers" (needs libarc >= 1.8.0).

Needs nemo_toolkit, torch, onnx (inference only; nothing from any training code). Large temporary graphs go to --work
(default OUT/.work), one at a time. Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, glob, hashlib, json, os, shutil, sys

import numpy as np
import torch


class JointEnc(torch.nn.Module):
    def __init__(self, j):
        super().__init__()
        self.enc = j.enc

    def forward(self, enc):
        return self.enc(enc)


class PredStep(torch.nn.Module):
    """one prediction-net step: embedding -> LSTM -> joint.pred (so the joint only adds f + g)"""

    def __init__(self, d, j):
        super().__init__()
        self.embed = d.prediction["embed"]
        self.rnn = d.prediction["dec_rnn"]
        self.pred = j.pred

    def forward(self, y, h, c):
        e = self.embed(y).transpose(0, 1)                 # [1, B, H]
        o, (h2, c2) = self.rnn(e, (h, c))
        return self.pred(o[0]), h2, c2


class JointNet(torch.nn.Module):
    def __init__(self, j):
        super().__init__()
        self.net = j.joint_net

    def forward(self, f, g):
        return self.net(f + g)


def _tensors(g):
    import onnx
    yield from g.initializer
    for n in g.node:
        for at in n.attribute:
            if at.type == onnx.AttributeProto.TENSOR:
                yield at.t


class SharedWeights:
    """one external-data file shared by several graphs: identical initializers (dtype, dims, bytes) are stored once"""

    def __init__(self, path, threshold=1024):
        self.path, self.threshold, self.idx = path, threshold, {}
        self.f = open(path, "wb")
        self.n_shared = self.n_new = 0

    def add_graph(self, src_onnx, dst_onnx, early=()):
        import onnx
        from onnx.external_data_helper import set_external_data
        m = onnx.load(src_onnx)                           # pulls the graph's own external data into memory
        loc = os.path.basename(self.path)
        for q in early:                                   # the layer's own output (after norm_out) as a graph output
            t = f"/layers.{q}/norm_out/LayerNormalization_output_0"
            assert any(t in n.output for n in m.graph.node), f"{src_onnx}: no tensor {t}"
            m.graph.node.append(onnx.helper.make_node("Identity", [t], [f"layer_{q}"], name=f"/early/layer_{q}"))
            m.graph.output.append(onnx.helper.make_tensor_value_info(f"layer_{q}", onnx.TensorProto.FLOAT, [1, None, None]))
        for t in _tensors(m.graph):
            if not t.HasField("raw_data") or len(t.raw_data) < self.threshold:
                continue
            k = (t.data_type, tuple(t.dims), hashlib.sha1(t.raw_data).hexdigest())
            if k in self.idx:
                self.n_shared += 1
            else:
                off = self.f.tell()
                pad = (-off) % 64                         # 64-byte aligned (mmap-friendly)
                self.f.write(b"\0" * pad)
                off += pad
                self.f.write(t.raw_data)
                self.idx[k] = (off, len(t.raw_data))
                self.n_new += 1
            off, ln = self.idx[k]
            set_external_data(t, location=loc, offset=off, length=ln)
            t.data_location = onnx.TensorProto.EXTERNAL
            t.ClearField("raw_data")
        self.f.flush()
        onnx.save_model(m, dst_onnx)
        return os.path.getsize(dst_onnx)

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--att", nargs="+", default=["70,1", "70,6"])
    ap.add_argument("--default_att", default="70,1")
    ap.add_argument("--early", nargs="*", type=int, default=[], help="encoder layers (0-based) whose outputs the graphs also return")
    ap.add_argument("--work", default="")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    work = a.work or os.path.join(a.out, ".work")
    os.makedirs(work, exist_ok=True)
    from nemo.collections.asr.models import ASRModel
    m = ASRModel.restore_from(a.nemo, map_location="cpu").eval()
    if hasattr(m, "cur_decoder"):
        m.change_decoding_strategy(decoder_type="rnnt")
    enc = m.encoder
    store = SharedWeights(os.path.join(a.out, "encoder.weights"))
    looks, sizes = {}, {}
    for att_s in a.att:
        att = [int(x) for x in att_s.split(",")]
        tag = f"{att[0]}_{att[1]}"
        enc.set_default_att_context_size(att)
        m.set_export_config({"cache_support": "True"})    # re-runs encoder.setup_streaming_params()
        sc = enc.streaming_cfg
        drop = int(sc.drop_extra_pre_encoded)
        for name, d in ((f"encoder_first_{tag}", 0), (f"encoder_{tag}", drop)):
            enc.streaming_cfg.drop_extra_pre_encoded = d   # traced into the graph as a constant
            tmp = os.path.join(work, name)
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            enc.export(os.path.join(tmp, "g.onnx"), onnx_opset_version=a.opset, check_trace=False, verbose=False)
            sizes[name] = store.add_graph(os.path.join(tmp, "g.onnx"), os.path.join(a.out, name + ".onnx"), a.early)
            shutil.rmtree(tmp)
            print(name, sizes[name], "new", store.n_new, "shared", store.n_shared, flush=True)
        enc.streaming_cfg.drop_extra_pre_encoded = drop
        looks[att_s] = dict(att_context_size=att, graph=f"encoder_{tag}.onnx", first_chunk_graph=f"encoder_first_{tag}.onnx",
                            first_chunk_frames=int(sc.chunk_size[0]), shift_size_frames=int(sc.shift_size[1]),
                            chunk_size_frames=list(map(int, sc.chunk_size)), pre_encode_cache_size=int(sc.pre_encode_cache_size[1]),
                            drop_extra_pre_encoded=drop, valid_out_len=int(sc.valid_out_len),
                            chunk_ms=10 * int(sc.shift_size[1]), lookahead_ms=10 * int(enc.subsampling_factor) * att[1])
    store.close()
    shutil.rmtree(work, ignore_errors=True)

    d, j = m.decoder, m.joint
    H, L = int(d.pred_hidden), int(d.pred_rnn_layers)
    J = int(j.joint_hidden) if hasattr(j, "joint_hidden") else int(j.enc.out_features)
    D = int(enc.d_model)
    with torch.no_grad():
        torch.onnx.export(JointEnc(j), (torch.randn(1, 7, D),), f"{a.out}/joint_enc.onnx", input_names=["enc"], output_names=["f"],
                          dynamic_axes={"enc": {0: "B", 1: "T"}, "f": {0: "B", 1: "T"}}, opset_version=a.opset, dynamo=False)
        torch.onnx.export(PredStep(d, j), (torch.zeros(1, 1, dtype=torch.long), torch.zeros(L, 1, H), torch.zeros(L, 1, H)),
                          f"{a.out}/decoder.onnx", input_names=["y", "h", "c"], output_names=["g", "h_out", "c_out"],
                          dynamic_axes={"y": {0: "B"}, "h": {1: "B"}, "c": {1: "B"}, "g": {0: "B"}, "h_out": {1: "B"}, "c_out": {1: "B"}},
                          opset_version=a.opset, dynamo=False)
        torch.onnx.export(JointNet(j), (torch.randn(1, J), torch.randn(1, J)), f"{a.out}/joint_net.onnx", input_names=["f", "g"],
                          output_names=["logits"], dynamic_axes={"f": {0: "N"}, "g": {0: "N"}, "logits": {0: "N"}},
                          opset_version=a.opset, dynamo=False)

    fz = m.preprocessor.featurizer
    np.savez(f"{a.out}/frontend.npz", window=fz.window.float().numpy(), fb=fz.fb[0].float().numpy())
    tok = m.tokenizer
    with open(f"{a.out}/tokens.txt", "w") as f:
        for i in range(tok.vocab_size):
            f.write(f"{tok.ids_to_tokens([i])[0]} {i}\n")
        f.write(f"<blk> {tok.vocab_size}\n")
    spm = getattr(tok, "tokenizer", None)
    if spm is not None and hasattr(spm, "serialized_model_proto"):
        open(f"{a.out}/tokenizer.model", "wb").write(spm.serialized_model_proto())
    pc = m.cfg.preprocessor
    dflt = looks[a.default_att]
    cfg = dict(
        format="arc-at2-asr-1", source=os.path.basename(a.nemo), att_context_style=enc.att_context_style,
        sample_rate=int(pc.sample_rate), n_fft=int(fz.n_fft), win_length=int(fz.win_length), hop_length=int(fz.hop_length),
        n_mels=int(pc.features), preemph=float(fz.preemph), log_zero_guard_value=float(fz.log_zero_guard_value),
        mag_power=float(fz.mag_power), normalize=str(pc.normalize), stft_center=True, stft_pad_mode="constant",
        mel_frames="n_samples // hop_length + 1",
        subsampling_factor=int(enc.subsampling_factor), sampling_frames=list(map(int, enc.pre_encode.get_sampling_frames())),
        n_layers=len(enc.layers), d_model=D, conv_cache=int(enc.conv_context_size[0]),
        last_channel_cache_size=int(enc.streaming_cfg.last_channel_cache_size), encoder_frame_ms=10 * int(enc.subsampling_factor),
        pred_hidden=H, pred_rnn_layers=L, joint_hidden=J, vocab_size=int(tok.vocab_size), blank_id=int(tok.vocab_size),
        max_symbols_per_frame=int(m.cfg.decoding.greedy.get("max_symbols", 10) or 10),
        lookaheads=looks, default_lookahead=a.default_att,
        tail_pad_s=0.5,   # silence appended to each utterance before streaming: keeps the last words (see arc_at2_asr.c)
        # the nft2 keys of the default lookahead, so an nft2-style reader works unchanged
        att_context_size=dflt["att_context_size"], chunk_size_frames=dflt["chunk_size_frames"],
        shift_size_frames=[dflt["first_chunk_frames"], dflt["shift_size_frames"]], pre_encode_cache_size=[0, dflt["pre_encode_cache_size"]],
        drop_extra_pre_encoded=dflt["drop_extra_pre_encoded"], valid_out_len=dflt["valid_out_len"],
        first_chunk_graph=dflt["first_chunk_graph"], first_chunk_frames=dflt["first_chunk_frames"], first_pre_encode_cache=0,
        streaming_note="chunk 0: encoder_first_<L>.onnx on the first chunk_size_frames[0] mel frames (no pre-encode cache); then "
                       "encoder_<L>.onnx on [last pre_encode_cache_size mel frames already fed | shift_size_frames new]; layer caches "
                       "carry over; a final chunk shorter than sampling_frames[1] is dropped (NeMo CacheAwareStreamingAudioBuffer), so "
                       "tail_pad_s of silence goes after each utterance; streamed mel = the n // hop valid frames.",
        sizes=sizes,
    )
    if a.early:
        assert a.early == sorted(set(a.early)) and 0 <= a.early[0] and a.early[-1] < len(enc.layers), a.early
        cfg["early_layers"] = dict(layers=a.early, outputs=[f"layer_{q}" for q in a.early])
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    for fn in sorted(os.listdir(a.out)):
        print(fn, os.path.getsize(f"{a.out}/{fn}"))


if __name__ == "__main__":
    main()
