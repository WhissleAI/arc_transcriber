#!/usr/bin/env python3
"""int8 Arc Transcriber v2 ASR: ONNX Runtime dynamic quantisation (int8 weights, activations quantised on the fly) of
the encoder graphs exported by tools/export_at2_asr.py; one shared encoder.weights again.

    python c/tools/quantize_at2_asr.py --src MODELS/at2/asr --dst MODELS/at2/asr_int8 [--ops MatMul] [--per_channel]
        [--exclude_regex '^/pre_encode/'] [--work DIR]

The RNNT nets (decoder, joint) stay fp32 (small, and they decide every token). Other files are copied.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, json, os, re, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_at2_asr import SharedWeights   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--ops", default="MatMul"); ap.add_argument("--per_channel", action="store_true")
    ap.add_argument("--exclude_regex", default=""); ap.add_argument("--work", default="")
    a = ap.parse_args()
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(a.dst, exist_ok=True)
    work = a.work or os.path.join(a.dst, ".work")
    os.makedirs(work, exist_ok=True)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    graphs = []
    for lk in cfg["lookaheads"].values():
        graphs += [lk["first_chunk_graph"], lk["graph"]]
    for fn in os.listdir(a.src):
        p = os.path.join(a.src, fn)
        if os.path.isfile(p) and fn not in graphs and fn != "encoder.weights" and fn != "config.json":
            shutil.copy(p, os.path.join(a.dst, fn))
    store = SharedWeights(os.path.join(a.dst, "encoder.weights"))
    ops = [o for o in a.ops.split(",") if o]
    rep = {}
    for g in graphs:
        src = os.path.join(a.src, g)
        excl = []
        if a.exclude_regex:
            excl = [n.name for n in onnx.load(src, load_external_data=False).graph.node if re.search(a.exclude_regex, n.name)]
        tmp = os.path.join(work, "q.onnx")
        quantize_dynamic(src, tmp, op_types_to_quantize=ops, per_channel=a.per_channel, weight_type=QuantType.QInt8,
                         nodes_to_exclude=excl, use_external_data_format=True, extra_options={"MatMulConstBOnly": True})
        rep[g] = dict(bytes=store.add_graph(tmp, os.path.join(a.dst, g)), excluded=len(excl))
        for fn in os.listdir(work):
            os.remove(os.path.join(work, fn))
        print(g, rep[g], "new", store.n_new, "shared", store.n_shared, flush=True)
    store.close()
    shutil.rmtree(work, ignore_errors=True)
    rep["encoder.weights"] = dict(bytes=os.path.getsize(os.path.join(a.dst, "encoder.weights")))
    cfg["quantization"] = dict(kind="onnxruntime quantize_dynamic", weight_type="int8", ops=ops, per_channel=a.per_channel,
                               exclude_regex=a.exclude_regex, plan=rep, rnnt="fp32")
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
