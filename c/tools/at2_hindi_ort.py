#!/usr/bin/env python3
"""Arc Transcriber v2 Hindi head on ONNX Runtime: the generation loop libarc's C mirrors (greedy, beam with length
penalty, no-repeat n-gram), the pruned-vocab detokeniser, and a parity check against reference dumps.

  python at2_hindi_ort.py --model <model>/hindi --ref <dump dir> [--int8 1] [--threads 4] [--beams 1,4] [--keys text_test]

A reference dump is <key>.npz with cls [512], words [W,512] (absent: no words), audio [T,512] (absent: text path),
pieces [L], piece_word [L], n_words, greedy / beam4 (target ids, no EOS) plus index_*.jsonl (key, greedy, beam4 text, ref).
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, glob, json, os, re, time

import numpy as np

BOS, PAD, EOS, UNK = 0, 1, 2, 3
NEG = np.float32(-1e9)


class Vocab:
    def __init__(self, path):
        v = json.load(open(path, encoding="utf-8"))
        self.pieces, self.special = v["pieces"], set(v["special"])

    def decode(self, ids):
        s = "".join(self.pieces[i] for i in ids if i > UNK and i not in self.special).replace("▁", " ")
        return re.sub(r"\s+", " ", s).strip()


def prepare(z, n_tok=1024, d_trunk=512):
    """dump / trunk outputs -> the bridge graph's inputs (always non-empty: masked dummies for absent parts)"""
    pieces, pw = np.asarray(z["pieces"], np.int64), np.asarray(z["piece_word"], np.int64)
    if pieces.size == 0:
        pieces, pw = np.array([n_tok], np.int64), np.array([-1], np.int64)
    words = z["words"] if "words" in z and z["words"] is not None else np.zeros((1, d_trunk), np.float32)
    if "audio" in z and z["audio"] is not None:
        audio = z["audio"]; am = np.ones(len(audio), bool)
    else:
        audio = np.zeros((1, d_trunk), np.float32); am = np.zeros(1, bool)
    return dict(cls=np.asarray(z["cls"], np.float32)[None], words=np.asarray(words, np.float32)[None],
                pieces=pieces[None], piece_word=pw[None], audio=np.asarray(audio, np.float32)[None], audio_mask=am[None])


class HindiORT:
    def __init__(self, model_dir, int8=False, threads=4):
        import onnxruntime as ort
        self.cfg = json.load(open(f"{model_dir}/hindi_config.json"))
        self.vocab = Vocab(f"{model_dir}/hindi_vocab.json")
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.bridge = ort.InferenceSession(f"{model_dir}/hindi_bridge.onnx", so, providers=["CPUExecutionProvider"])
        self.step = ort.InferenceSession(f"{model_dir}/hindi_step{'.int8' if int8 else ''}.onnx", so,
                                         providers=["CPUExecutionProvider"])

    def memory(self, inp):
        return self.bridge.run(None, inp)

    def generate(self, inp, n_words, beam=1, max_len=160, len_ratio=3.0, len_pen=1.0, no_repeat_ngram=3):
        c = self.cfg
        nL, H, dh, V, lang = c["layers"], c["heads"], c["head_dim"], c["vocab"], c["lang_tok"]
        mk, mv, mb = self.memory(inp)
        lim = min(int(max(int(n_words), 4) * len_ratio + 10), max_len)
        K = max(1, beam)
        sk = np.zeros((nL, K, H, 0, dh), np.float32); sv = sk

        def run(ids_last, t):
            return self.step.run(None, dict(ids=ids_last, t=np.array([t], np.int64), self_k=sk, self_v=sv, mem_k=mk,
                                            mem_v=mv, mem_bias=mb))
        ids = np.full((K, 1), EOS, np.int64)
        _, sk, sv = run(ids[:, -1:], 0)                    # the language token is forced at position 1
        ids = np.concatenate([ids, np.full((K, 1), lang, np.int64)], 1)
        t0 = 1
        score = np.zeros(K, np.float32); score[1:] = NEG
        done = np.zeros(K, bool); out_len = np.zeros(K, np.int64)
        for t in range(t0, max_len):
            lp, sk, sv = run(ids[:, -1:], t)
            lp = lp.astype(np.float32)
            lp[:, PAD] = NEG; lp[:, BOS] = NEG
            fe = (t + 1 >= lim) & ~done
            lp[fe] = NEG; lp[fe, EOS] = 0.0
            lp[done] = NEG; lp[done, PAD] = 0.0
            n_ = no_repeat_ngram
            if n_ and ids.shape[1] >= n_:
                for r in range(K):
                    seq = ids[r, 1 + t0:].tolist()
                    if len(seq) < n_ - 1 or done[r]:
                        continue
                    pref = seq[-(n_ - 1):]
                    ban = [seq[i + n_ - 1] for i in range(len(seq) - n_ + 1) if seq[i:i + n_ - 1] == pref]
                    if ban:
                        lp[r, ban] = NEG
            if K == 1:
                nxt = lp.argmax(-1)
            else:
                cand = (score[:, None] + lp).reshape(-1)
                idx = np.argsort(-cand, kind="stable")[:K]
                score = cand[idx]
                bi = idx // V; nxt = idx % V
                ids, done, out_len = ids[bi], done[bi], out_len[bi]
                sk, sv = sk[:, bi], sv[:, bi]
            out_len = out_len + (~done)
            done = done | (nxt == EOS)
            ids = np.concatenate([ids, nxt[:, None].astype(np.int64)], 1)
            if done.all():
                break
        best = 0
        if K > 1:
            best = int(np.argmax(score / np.maximum(out_len, 1).astype(np.float32) ** len_pen))
        seq = []
        for x in ids[best, 1 + t0:].tolist():
            if x in (EOS, PAD):
                break
            seq.append(x)
        return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--int8", type=int, default=0, help="1: the 8-bit decoder step")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--beams", default="1,4")
    ap.add_argument("--keys", default="", help="key prefix filter")
    ap.add_argument("--out", default="")
    A = ap.parse_args()
    m = HindiORT(A.model, A.int8, A.threads)
    idx = {}
    for f in glob.glob(f"{A.ref}/index_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); idx[r["key"]] = r
    keys = sorted(k for k in idx if k.startswith(A.keys))
    res, hyps = {}, []
    for b in [int(x) for x in A.beams.split(",")]:
        name = "greedy" if b == 1 else f"beam{b}"
        same_ids = same_txt = 0; ms = []; by = {}
        for k in keys:
            z = dict(np.load(f"{A.ref}/{k}.npz"))
            t1 = time.time()
            ids = m.generate(prepare(z), int(z["n_words"]), beam=b)
            ms.append((time.time() - t1) * 1000)
            txt = m.vocab.decode(ids)
            same_ids += ids == z[name].tolist()
            same_txt += txt == idx[k][name]
            by[k] = txt
            hyps.append(dict(key=k, beam=b, ort=txt, torch=idx[k][name], same=ids == z[name].tolist()))
        part = {}
        for grp in sorted({k.rsplit("_", 1)[0] for k in keys}):
            ks = [k for k in keys if k.rsplit("_", 1)[0] == grp]
            e = dict(n=len(ks), text_identical=sum(by[k] == idx[k][name] for k in ks))
            if all("ref" in idx[k] for k in ks):
                import sacrebleu
                refs = [[idx[k]["ref"] for k in ks]]
                e["chrf_pp_ort"] = round(sacrebleu.metrics.CHRF(word_order=2).corpus_score([by[k] for k in ks], refs).score, 2)
                e["chrf_pp_torch"] = round(sacrebleu.metrics.CHRF(word_order=2).corpus_score([idx[k][name] for k in ks], refs).score, 2)
            part[grp] = e
        res[name] = dict(n=len(keys), ids_identical=same_ids, text_identical=same_txt, ms_mean=round(float(np.mean(ms)), 1),
                         ms_p50=round(float(np.median(ms)), 1), groups=part)
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    if A.out:
        json.dump(dict(results=res, int8=A.int8, threads=A.threads), open(A.out, "w"), indent=1, ensure_ascii=False)
        with open(A.out + ".hyps.jsonl", "w", encoding="utf-8") as f:
            for h in hyps:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
