#!/bin/sh
# Prebuilt Arc Transcriber v2 binaries: libarc (static + shared), arc-at2, arc-at2-stream, arc-serve, arc.h and the
# Python binding, with ONNX Runtime (MIT) bundled in lib/, as one tarball for GitHub Release assets.
#
#   release/build_release.sh [--ort DIR] [--model DIR] [--out DIR] [--no-verify]
#
#   --ort DIR     an official ONNX Runtime release folder (include/, lib/; copied, not modified). Default: download the
#                 official onnxruntime-<os>-<arch>-$ORT_VERSION tarball from github.com/microsoft/onnxruntime into
#                 ${ARC_CACHE:-$HOME/.cache/arc}/ (sha256 checked when ORT_SHA256 is set).
#   --model DIR   a v2 model folder to verify the staged build against (default: $ARC_AT2_MODEL; none: skip the
#                 model checks, still check that the binaries load).
#   --out DIR     where the tarball goes (default: dist/).
#
# Runs on macOS arm64 and Linux x86_64 / aarch64 (cc, make, curl, tar; Linux also patchelf to make the arc-serve rpath
# relative). It builds in c/build/release-<platform>/ and deploy/build/release-<platform>/, stages
# dist/arc-transcriber-v2-<version>-<platform>/, fixes every rpath to the bundle's lib/, ad-hoc signs on macOS, then
# runs the staged binaries with the ONNX Runtime it was built against moved out of reach. It does not publish
# anything: upload dist/*.tar.gz and its .sha256 to a GitHub release yourself (docs/v2/prebuilt.md).
# Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE.
set -eu

ORT_VERSION=${ORT_VERSION:-1.23.2}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ORT=""
MODEL=${ARC_AT2_MODEL:-}
OUT="$ROOT/dist"
VERIFY=1
while [ $# -gt 0 ]; do
  case "$1" in
    --ort) ORT=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --no-verify) VERIFY=0; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

OS=$(uname -s); ARCH=$(uname -m)
case "$OS-$ARCH" in
  Darwin-arm64) PLAT=macos-arm64; ORT_PKG=onnxruntime-osx-arm64-$ORT_VERSION; SO=dylib ;;
  Linux-x86_64) PLAT=linux-x86_64; ORT_PKG=onnxruntime-linux-x64-$ORT_VERSION; SO=so ;;
  Linux-aarch64) PLAT=linux-aarch64; ORT_PKG=onnxruntime-linux-aarch64-$ORT_VERSION; SO=so ;;
  *) echo "unsupported platform $OS-$ARCH (macOS arm64, Linux x86_64 / aarch64)" >&2; exit 2 ;;
esac
VERSION=$(sed -n 's/^#define ARC_VERSION "\(.*\)"/\1/p' "$ROOT/c/include/arc.h")
NAME=arc-transcriber-v2-$VERSION-$PLAT
STAGE="$OUT/$NAME"
NPROC=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
echo "== $NAME (ONNX Runtime $ORT_VERSION)"

# ---------------------------------------------------------------- ONNX Runtime
if [ -z "$ORT" ]; then
  CACHE=${ARC_CACHE:-$HOME/.cache/arc}
  ORT="$CACHE/$ORT_PKG"
  if [ ! -f "$ORT/lib/libonnxruntime.$SO" ] && [ ! -f "$ORT/lib/libonnxruntime.so" ]; then
    mkdir -p "$CACHE"
    URL=https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$ORT_PKG.tgz
    echo "== downloading $URL"
    curl -fL --retry 3 -o "$CACHE/$ORT_PKG.tgz" "$URL"
    if [ -n "${ORT_SHA256:-}" ]; then
      GOT=$( (shasum -a 256 "$CACHE/$ORT_PKG.tgz" 2>/dev/null || sha256sum "$CACHE/$ORT_PKG.tgz") | cut -d' ' -f1)
      [ "$GOT" = "$ORT_SHA256" ] || { echo "sha256 mismatch for $ORT_PKG.tgz: $GOT" >&2; exit 1; }
    fi
    tar -xzf "$CACHE/$ORT_PKG.tgz" -C "$CACHE"
  fi
fi
ORT=$(cd "$ORT" && pwd)
[ -f "$ORT/include/onnxruntime_c_api.h" ] || {
  echo "$ORT: no include/onnxruntime_c_api.h (an official ONNX Runtime release folder is expected)" >&2; exit 1; }
# build against a private copy, so the verification below can hide it without touching the caller's folder
CB=build/release-$PLAT
ORT_COPY="$ROOT/c/$CB/onnxruntime"
rm -rf "$ORT_COPY"
mkdir -p "$ROOT/c/$CB"
cp -R "$ORT" "$ORT_COPY"
ORT=$ORT_COPY

# ---------------------------------------------------------------- build
make -C "$ROOT/c" -j"$NPROC" B="$CB" ARC_ORT="$ORT" \
  "$CB/libarc.a" "$CB/libarc.$SO" "$CB/arc-at2" "$CB/arc-at2-stream"
make -C "$ROOT/c" -j"$NPROC" B="$CB" ARC_ORT="$ORT" test
# arc-serve, linked against the libarc.a just built (deploy/build/release-<platform>/arc-serve)
rm -rf "$ROOT/deploy/$CB"
make -C "$ROOT/deploy" -j"$NPROC" B="$CB" ARC_ORT="$ORT" LIBARC="../c/$CB/libarc.a" LIBARC_RULE="$CB/libarc.a"

# ---------------------------------------------------------------- stage
rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/include" "$STAGE/python" "$STAGE/licenses/onnxruntime"
cp "$ROOT/c/$CB/arc-at2" "$ROOT/c/$CB/arc-at2-stream" "$ROOT/deploy/build/release-$PLAT/arc-serve" "$STAGE/bin/"
cp "$ROOT/c/$CB/libarc.a" "$ROOT/c/$CB/libarc.$SO" "$STAGE/lib/"
cp "$ROOT/c/include/arc.h" "$STAGE/include/"
# ONNX Runtime: the versioned library plus the names the linker recorded (copied, not symlinked: zip-safe)
for f in "$ORT"/lib/libonnxruntime*."$SO"* ; do
  case "$f" in *.dSYM*) continue ;; esac
  [ -e "$f" ] && cp -L "$f" "$STAGE/lib/"
done
cp "$ORT/LICENSE" "$STAGE/licenses/onnxruntime/LICENSE"
[ -f "$ORT/ThirdPartyNotices.txt" ] && cp "$ORT/ThirdPartyNotices.txt" "$STAGE/licenses/onnxruntime/"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/"
[ -f "$ROOT/MODEL_NOTICE.md" ] && cp "$ROOT/MODEL_NOTICE.md" "$STAGE/"
# the Python binding: run from python/ (PYTHONPATH) it finds ../lib/libarc on its own; once pip-installed elsewhere,
# set ARC_LIB=<bundle>/lib/libarc.$SO
mkdir -p "$STAGE/python/arc_at2"
cp "$ROOT/bindings/python/pyproject.toml" "$ROOT/bindings/python/README.md" "$STAGE/python/"
cp "$ROOT"/bindings/python/arc_at2/*.py "$STAGE/python/arc_at2/"

# ---------------------------------------------------------------- rpaths: everything finds lib/ relative to itself
if [ "$OS" = Darwin ]; then
  PATH="/usr/bin:$PATH"   # Apple's install_name_tool / otool / codesign, not a cctools port from another toolchain
  fix() {   # $1 file, $2 the relative rpath to keep
    for rp in $(otool -l "$1" | awk '/LC_RPATH/{getline; getline; print $2}'); do
      case "$rp" in @*) ;; *) install_name_tool -delete_rpath "$rp" "$1" ;; esac
    done
    otool -l "$1" | grep -q "path $2 " || install_name_tool -add_rpath "$2" "$1"
    codesign -f -s - "$1" 2>/dev/null
  }
  for b in "$STAGE"/bin/*; do fix "$b" @executable_path/../lib; done
  fix "$STAGE/lib/libarc.dylib" @loader_path
  for o in "$STAGE"/lib/libonnxruntime*.dylib; do codesign -f -s - "$o" 2>/dev/null; done
else
  if command -v patchelf >/dev/null; then
    for b in "$STAGE"/bin/*; do patchelf --set-rpath '$ORIGIN/../lib' "$b"; done
    patchelf --set-rpath '$ORIGIN' "$STAGE/lib/libarc.so"
  else
    echo "warning: patchelf not found: the binaries keep the build's ONNX Runtime rpath; set LD_LIBRARY_PATH=<bundle>/lib" >&2
  fi
fi

cat > "$STAGE/README.txt" <<EOF
Arc Transcriber v2 prebuilt, libarc $VERSION for $PLAT (ONNX Runtime $ORT_VERSION bundled in lib/, MIT, see licenses/).
No Docker, no Python needed for the binaries. The model weights are not included: fetch a bundle first
(scripts/fetch_model.sh at2-v2-int8 in the arc_transcriber repo).

  bin/arc-at2 MODEL_DIR clip.wav [--hindi]          one-shot transcript + tags + names
  bin/arc-at2-stream MODEL_DIR clip.wav             live streaming from a file
  bin/arc-serve --model MODEL_DIR --port 8080        HTTP + WebSocket service (deploy/README.md)
  include/arc.h + lib/libarc.a or lib/libarc.$SO     the C API (arc_at2_open, ...)
  python/                                            PYTHONPATH=python (import arc_at2; numpy needed), or
                                                     pip install ./python and ARC_LIB=<this folder>/lib/libarc.$SO

Docs: docs/v2/ in the arc_transcriber repo. Licence: LICENSE (CC BY-NC 4.0 + Whissle terms), NOTICE.
EOF

# ---------------------------------------------------------------- verify the staged copy, with the build's ORT hidden
if [ "$VERIFY" = 1 ]; then
  echo "== verify"
  HIDE="$ORT.hidden-$$"
  mv "$ORT" "$HIDE"
  trap 'mv "$HIDE" "$ORT" 2>/dev/null || true' EXIT INT TERM
  if [ "$OS" = Darwin ]; then
    for f in "$STAGE"/bin/* "$STAGE"/lib/libarc.dylib; do   # load commands and rpaths only (not otool's header line)
      if { otool -L "$f" | tail -n +2; otool -l "$f" | awk '/LC_RPATH/{getline; getline; print}'; } | grep -q "$HOME"; then
        echo "$f: an absolute home path in a load command or rpath" >&2; exit 1
      fi
    done
  fi
  if [ -n "$MODEL" ]; then
    "$STAGE/bin/arc-at2" "$MODEL" "$ROOT/examples/example_synth.wav" > "$OUT/verify-arc-at2.txt" 2>&1 \
      || { cat "$OUT/verify-arc-at2.txt"; exit 1; }
    grep -q '"rtfx"' "$OUT/verify-arc-at2.txt" && echo "arc-at2 ok: $(grep -o '"rtfx": [0-9.]*' "$OUT/verify-arc-at2.txt")"
    PORT=$((20000 + $$ % 20000))
    "$STAGE/bin/arc-serve" --host 127.0.0.1 --port "$PORT" --model "$MODEL" > "$OUT/verify-arc-serve.log" 2>&1 &
    SPID=$!
    ok=0
    for _ in $(seq 1 120); do
      if curl -fs "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then ok=1; break; fi
      kill -0 "$SPID" 2>/dev/null || break
      sleep 1
    done
    if [ "$ok" = 1 ]; then
      curl -fs "http://127.0.0.1:$PORT/v1/audio/transcriptions" -F file=@"$ROOT/examples/example_synth.wav" -F response_format=text \
        > "$OUT/verify-arc-serve.txt" && echo "arc-serve ok: $(head -c 80 "$OUT/verify-arc-serve.txt")..."
    fi
    kill "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
    [ "$ok" = 1 ] || { echo "arc-serve did not come up:"; cat "$OUT/verify-arc-serve.log"; exit 1; }
    if command -v python3 >/dev/null && python3 -c "import numpy" 2>/dev/null; then
      PYTHONPATH="$STAGE/python" ARC_LIB= python3 -c "
import arc_at2, sys
m = arc_at2.Model(sys.argv[1]); r = m.tag_text('call Jabari Smith')
assert arc_at2.backend() != 'none', 'no ORT'
print('python ok:', arc_at2._lib.lib()._path.replace(sys.argv[2], '<bundle>'), [(t.tag, t.text) for t in r.utterance.tags][:2])
" "$MODEL" "$STAGE"
    fi
  else
    "$STAGE/bin/arc-at2" 2>&1 | head -1 | grep -q usage && echo "arc-at2 loads (no --model: model checks skipped)"
  fi
  mv "$HIDE" "$ORT"
  trap - EXIT INT TERM
fi

# ---------------------------------------------------------------- package
( cd "$OUT" && tar -czf "$NAME.tar.gz" "$NAME" && (shasum -a 256 "$NAME.tar.gz" 2>/dev/null || sha256sum "$NAME.tar.gz") > "$NAME.tar.gz.sha256" )
echo "== $OUT/$NAME.tar.gz ($(du -h "$OUT/$NAME.tar.gz" | cut -f1)); sha256 in $NAME.tar.gz.sha256"
echo "   not published: attach both files to a GitHub release (docs/v2/prebuilt.md)"
