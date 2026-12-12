#!/usr/bin/env python3
"""Reference dumps -> fixtures for build/nft2/test_at2_hindi (the C Hindi head vs PyTorch).

  python dump_at2_hindi.py --ref <dump dir> --out <fixture dir> [--keys text_test,audio_]

A reference dump is <key>.npz (cls [512], words [W,512] (absent: no words), audio [T,512] (absent: text path), pieces [L],
piece_word [L], n_words, greedy / beam4: target ids without EOS) plus index_*.jsonl (key, greedy, beam4: their text),
written from the PyTorch model (the tag trunk's outputs for the row's words, and audio on the audio path). The fixture
dir gets hindi_ref.jsonl and <key>.{cls,words,audio}.npy (float32).
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import argparse, glob, json, os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="", help="comma-separated key prefixes")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    idx = {}
    for f in glob.glob(f"{A.ref}/index_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); idx[r["key"]] = r
    pre = [p for p in A.keys.split(",") if p]
    keys = sorted(k for k in idx if not pre or any(k.startswith(p) for p in pre))
    with open(f"{A.out}/hindi_ref.jsonl", "w", encoding="utf-8") as f:
        for k in keys:
            z = np.load(f"{A.ref}/{k}.npz")
            np.save(f"{A.out}/{k}.cls.npy", z["cls"].astype(np.float32))
            if "words" in z:
                np.save(f"{A.out}/{k}.words.npy", z["words"].astype(np.float32))
            if "audio" in z:
                np.save(f"{A.out}/{k}.audio.npy", z["audio"].astype(np.float32))
            f.write(json.dumps(dict(key=k, n_words=int(z["n_words"]), pieces=z["pieces"].tolist(),
                                    piece_word=z["piece_word"].tolist(), words="words" in z, audio="audio" in z,
                                    greedy=z["greedy"].tolist(), beam4=z["beam4"].tolist(),
                                    greedy_text=idx[k]["greedy"], beam4_text=idx[k]["beam4"]), ensure_ascii=False) + "\n")
    print(f"{len(keys)} rows -> {A.out}")


if __name__ == "__main__":
    main()
