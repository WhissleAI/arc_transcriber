# Prebuilt binaries

`release/build_release.sh` builds the release assets for the platform it runs on. Each one is a single tarball,
`arc-transcriber-v2-<libarc version>-<platform>.tar.gz`, plus a `.sha256` file. No Docker is involved and nothing is
published: you attach the files to a GitHub release yourself.

```
arc-transcriber-v2-1.8.1-macos-arm64/
  bin/arc-at2, bin/arc-at2-stream, bin/arc-serve     find lib/ relative to themselves (rpath @executable_path/../lib, $ORIGIN/../lib)
  lib/libarc.a, lib/libarc.dylib (.so)               the C API; libarc.dylib finds ONNX Runtime beside it
  lib/libonnxruntime.*                               ONNX Runtime (official build, MIT)
  include/arc.h
  python/arc_at2/, python/pyproject.toml             the binding; run from python/ it finds ../lib on its own
  licenses/onnxruntime/LICENSE, ThirdPartyNotices.txt
  LICENSE, NOTICE, README.txt
```

The tarball has no model weights. Get a bundle separately; the binaries take its folder as their first argument
(`--model` for arc-serve).

## Build

```bash
release/build_release.sh --model /path/to/at2-v2-int8            # downloads ONNX Runtime 1.23.2 into ~/.cache/arc
release/build_release.sh --ort /path/to/onnxruntime-osx-arm64-1.23.2 --model /path/to/at2-v2-int8
```

What the script does:

1. **ONNX Runtime.** It copies the official release folder (`--ort`, or the download; set `ORT_SHA256` to pin the
   tarball's hash) into `c/build/release-<platform>/onnxruntime`. The folder you pass is never modified.
2. **Build.** It builds `libarc.a`, `libarc.<so>`, `arc-at2` and `arc-at2-stream` in `c/build/release-<platform>/`,
   runs `make test`, and builds `arc-serve` against that `libarc.a`.
3. **Stage.** It assembles the folder shown above. Every rpath is made relative to the bundle: `install_name_tool`
   on macOS, followed by an ad-hoc `codesign`; `patchelf` on Linux. On macOS it also checks that no load command or
   rpath points into your home folder.
4. **Verify, with the build's ONNX Runtime moved out of reach.** It runs `bin/arc-at2` on
   `examples/example_synth.wav`, starts `bin/arc-serve` on a free local port and checks `/health` and a
   transcription, and loads the Python binding from `python/`. Without `--model`, it only checks that the binaries load.
5. **Package.** It writes `dist/<name>.tar.gz` and `.sha256`.

### macOS arm64

This was built and verified on Apple silicon with ONNX Runtime 1.23.2: arc-at2, arc-serve and Python all ran from
the staged folder. The binaries are ad-hoc signed, not notarised. Gatekeeper may quarantine a downloaded copy; clear
it with `xattr -dr com.apple.quarantine arc-transcriber-v2-*`, or sign and notarise with your Developer ID before you
publish.

### Linux x86_64 (and aarch64)

Run the same script on the target platform: a glibc distribution such as Debian 12 or Ubuntu 22.04, with `cc`,
`make`, `curl` and `patchelf` (`apt install build-essential curl patchelf`). It downloads
`onnxruntime-linux-x64-1.23.2.tgz` (or `-aarch64-`). Without `patchelf`, the binaries keep the build's absolute
ONNX Runtime rpath; set `LD_LIBRARY_PATH=<bundle>/lib`. For the widest compatibility, build on the oldest glibc you
support. The Linux build has not been run as part of
this change.

## Publish (by hand)

```bash
gh release create v2-libarc-1.8.1 --draft --title "Arc Transcriber v2, libarc 1.8.1" \
    dist/arc-transcriber-v2-1.8.1-macos-arm64.tar.gz dist/arc-transcriber-v2-1.8.1-macos-arm64.tar.gz.sha256
```

Add the Linux tarball from a Linux run to the same draft, check the notes, then publish.

## Licences

libarc and the tools are CC BY-NC 4.0 with the Whissle terms (`LICENSE`). ONNX Runtime is MIT, and its licence and
third-party notices ship in `licenses/onnxruntime/`. Model bundles carry their own terms (`MODEL_NOTICE.md` in the
repo).
