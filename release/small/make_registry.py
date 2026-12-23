#!/usr/bin/env python3
"""models/NAME.json (the registry scripts/fetch_model.sh reads) for a model folder published on Hugging Face.

    python release/small/make_registry.py --name at2-full --folder full --dir RELEASE_DIR --out models/at2-full.json
    python release/small/make_registry.py --name at2-large --folder large --hf-revision REV --out models/at2-large.json

--dir: the local release folder (sizes and SHA-256 read from the files, checked against its SHA256SUMS). Without --dir the
file list, sizes and SHA-256 come from the Hugging Face repo itself (LFS metadata; small files are downloaded and hashed;
needs the token for the gated repo). URLs point at huggingface.co/REPO/resolve/REVISION/FOLDER/PATH (REVISION: a commit
sha pins the files; "main" follows the repo). One file per line, keys in the order fetch_model.sh parses.
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE."""
import argparse, hashlib, json, os

DESC = {
    "large": ("1step Arc Large (Arc Transcriber v2.1, int8)",
              "Live English transcript with inline tags, linked names, 39 tag heads and a Hindi line. Model folder for libarc "
              "arc_at2_open(dir) and arc-serve: asr/ (ONNX Runtime), tags/ (libarc), hindi/ (ONNX Runtime)."),
    "full": ("1step Arc Full",
             "Live English transcript (115M cache-aware streaming FastConformer) with the Arc tag heads and linked names. Model "
             "folder for libarc arc_at2_open(dir) and arc-serve: asr/ (ONNX Runtime), tags/ (libarc). Needs libarc 1.8.0+."),
    "mini": ("1step Arc Mini",
             "On-device English transcript (Moonshine-streaming-tiny, fine-tuned) with the Arc tag heads and an optional Hindi "
             "line. Model folder for libarc arc_at2_open(dir): asr/ and tags/ run on libarc's own C (no ONNX Runtime), "
             "hindi/ (ONNX Runtime)."),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--folder", required=True, choices=sorted(DESC))
    ap.add_argument("--dir", default="")
    ap.add_argument("--repo", default="WhissleAI/arc-transcriber")
    ap.add_argument("--hf-revision", default="main")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = []
    if a.dir:
        sums = {}
        for l in open(os.path.join(a.dir, "SHA256SUMS")):
            s, p = l.strip().split(None, 1)
            sums[p] = s
        for root, _, fs in os.walk(a.dir):
            for f in fs:
                p = os.path.join(root, f)
                r = os.path.relpath(p, a.dir)
                s = sha256(p)
                assert r in ("SHA256SUMS",) or sums.get(r) == s, f"{r}: not in SHA256SUMS or sha256 differs"
                files.append((r, os.path.getsize(p), s))
        version = json.load(open(os.path.join(a.dir, "MANIFEST.json"))).get("model_version", "")
    else:
        from huggingface_hub import HfApi, hf_hub_download
        info = HfApi().model_info(a.repo, revision=a.hf_revision, files_metadata=True)
        pre = a.folder + "/"
        for s in info.siblings:
            if not s.rfilename.startswith(pre):
                continue
            r = s.rfilename[len(pre):]
            if s.lfs:
                files.append((r, s.size, s.lfs.sha256))
            else:
                p = hf_hub_download(a.repo, s.rfilename, revision=info.sha)
                files.append((r, os.path.getsize(p), sha256(p)))
        man = json.load(open(hf_hub_download(a.repo, pre + "MANIFEST.json", revision=info.sha)))
        version = man.get("model_version", "")
    files.sort()
    title, desc = DESC[a.folder]
    base = f"https://huggingface.co/{a.repo}/resolve/{a.hf_revision}/{a.folder}"
    lines = ["{",
             f' "name": {json.dumps(a.name)},',
             f' "version": {json.dumps(version)},',
             f' "model": {json.dumps(title)},',
             f' "description": {json.dumps(desc)},',
             f' "total_bytes": {sum(f[1] for f in files)},',
             ' "licence": "CC BY-NC 4.0 and the Whissle terms (LICENSE), non-commercial use only; contains modified third-party '
             'models under their own licences (the folder\'s NOTICE / MANIFEST.json)",',
             f' "source": {json.dumps(f"https://huggingface.co/{a.repo}/tree/{a.hf_revision}/{a.folder} (gated: accept the terms, then HF_TOKEN or hf auth login)")},',
             f' "fetch": {json.dumps(f"scripts/fetch_model.sh {a.name}")},',
             ' "format_note": "one file per line; scripts/fetch_model.sh parses this file without a JSON library, so keep each '
             'entry on one line with the keys in this order",',
             ' "files": [']
    for i, (r, n, s) in enumerate(files):
        lines.append(f'  {{"path": {json.dumps(r)}, "size": {n}, "sha256": "{s}", "url": "{base}/{r}"}}' + ("," if i < len(files) - 1 else ""))
    lines += [" ]", "}"]
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.load(open(a.out))
    print(f"{a.out}: {len(files)} files, {sum(f[1] for f in files) / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
