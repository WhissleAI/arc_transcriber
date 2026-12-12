#!/bin/sh
# Arc Transcriber v2 live demo on this machine, in one command: checks the tools, gets ONNX Runtime, builds libarc and
# arc-serve, downloads and verifies the model (1.63 GB, once), and starts the server on 127.0.0.1 at a free port.
#
#   scripts/demo.sh            # = start: build, fetch, run; prints the URL to open
#   scripts/demo.sh stop       # stop the server this script started
#   scripts/demo.sh status     # running or not, and the URL
#   scripts/demo.sh restart
#   scripts/demo.sh logs       # follow the server log
#
# Env: ARC_PORT (default: the first free port from 8090), ARC_HOST (127.0.0.1), ARC_MODEL (at2-v2-int8),
#      ARC_MODEL_HOME (model cache, default ~/.cache/arc), ARC_ORT (an ONNX Runtime folder with include/ and lib/;
#      default: Homebrew's onnxruntime on macOS if installed, else the official release, downloaded into third_party/),
#      ARC_THREADS, ARC_LOOKAHEAD (70,6 | 70,1), ARC_HINDI (int8 | off).
# State (PID file, log) lives in deploy/build/demo/.
# Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE and MODEL_NOTICE.md.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${ARC_MODEL:-at2-v2-int8}
HOST=${ARC_HOST:-127.0.0.1}
RUN="$ROOT/deploy/build/demo"
PIDF="$RUN/arc-serve.pid"
PORTF="$RUN/arc-serve.port"
LOG="$RUN/arc-serve.log"
BIN="$ROOT/deploy/build/arc-serve"
ORT_VERSION=1.32.0

die() { echo "demo: $*" >&2; exit 1; }
say() { echo "demo: $*" >&2; }

running() {
  [ -f "$PIDF" ] || return 1
  pid=$(cat "$PIDF")
  kill -0 "$pid" 2>/dev/null || return 1
  ps -p "$pid" -o comm= 2>/dev/null | grep -q arc-serve
}
url() { echo "http://$HOST:$(cat "$PORTF" 2>/dev/null || echo '?')/"; }

# a port is free if nothing accepts a connection on it (curl exit 7: could not connect)
port_free() {
  rc=0; curl -s -o /dev/null --max-time 1 "http://$HOST:$1/" || rc=$?
  [ "$rc" = 7 ]
}

ncpu() { getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4; }

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'; else shasum -a 256 "$1" | awk '{print $1}'; fi
}

check_tools() {
  missing=""
  for t in cc make curl tar; do command -v "$t" >/dev/null 2>&1 || missing="$missing $t"; done
  command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1 || missing="$missing sha256sum"
  if [ -n "$missing" ]; then
    case "$(uname -s)" in
      Darwin) die "missing:$missing. Install the command line tools: xcode-select --install" ;;
      *) die "missing:$missing. On Debian/Ubuntu: sudo apt-get install build-essential curl ca-certificates" ;;
    esac
  fi
}

# ONNX Runtime: ARC_ORT, else Homebrew's (macOS), else the official release tarball in third_party/ (sha256-pinned)
find_ort() {
  if [ -n "${ARC_ORT:-}" ]; then
    [ -d "$ARC_ORT/lib" ] || die "ARC_ORT=$ARC_ORT has no lib/"
    echo "$ARC_ORT"; return
  fi
  os=$(uname -s); arch=$(uname -m)
  if [ "$os" = Darwin ] && command -v brew >/dev/null 2>&1; then
    p=$(brew --prefix onnxruntime 2>/dev/null || true)
    if [ -n "$p" ] && [ -f "$p/include/onnxruntime/onnxruntime_c_api.h" ]; then echo "$p"; return; fi
  fi
  case "$os/$arch" in
    Darwin/arm64) pkg=onnxruntime-osx-arm64-$ORT_VERSION; sum=8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043 ;;
    Linux/x86_64) pkg=onnxruntime-linux-x64-$ORT_VERSION; sum=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;;
    Linux/aarch64|Linux/arm64) pkg=onnxruntime-linux-aarch64-$ORT_VERSION; sum=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
    Darwin/x86_64) die "Intel Macs: brew install onnxruntime, then run this again (or set ARC_ORT)" ;;
    *) die "no ONNX Runtime release for $os/$arch; build or install ONNX Runtime and set ARC_ORT=/path (include/ and lib/)" ;;
  esac
  dir="$ROOT/third_party/$pkg"
  if [ ! -f "$dir/include/onnxruntime_c_api.h" ]; then
    mkdir -p "$ROOT/third_party"
    tgz="$ROOT/third_party/$pkg.tgz"
    say "downloading ONNX Runtime $ORT_VERSION ($pkg) into third_party/"
    curl -fL --retry 3 -sS -o "$tgz.part" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$pkg.tgz" \
      || die "could not download ONNX Runtime"
    [ "$(sha256 "$tgz.part")" = "$sum" ] || { rm -f "$tgz.part"; die "ONNX Runtime download: sha256 mismatch"; }
    mv "$tgz.part" "$tgz"
    tar -xzf "$tgz" -C "$ROOT/third_party" && rm -f "$tgz"
    [ -f "$dir/include/onnxruntime_c_api.h" ] || die "unexpected ONNX Runtime archive layout in $dir"
  fi
  echo "$dir"
}

start() {
  if running; then say "already running: pid $(cat "$PIDF")"; echo "open $(url)"; return 0; fi
  check_tools
  ort=$(find_ort)
  say "ONNX Runtime: $ort"
  say "building libarc + arc-serve (first build takes about a minute)"
  mkdir -p "$RUN"
  make -C "$ROOT/deploy" -j"$(ncpu)" ARC_ORT="$ort" > "$RUN/build.log" 2>&1 \
    || { tail -30 "$RUN/build.log" >&2; die "build failed; full log: deploy/build/demo/build.log"; }
  [ -x "$BIN" ] || die "build produced no $BIN"
  dir=$(sh "$ROOT/scripts/fetch_model.sh" "$MODEL")
  [ -f "$dir/.complete" ] || die "model $MODEL is not complete in $dir"

  if [ -n "${ARC_PORT:-}" ]; then
    port_free "$ARC_PORT" || die "port $ARC_PORT on $HOST is in use; pick another: ARC_PORT=8091 scripts/demo.sh"
    port=$ARC_PORT
  else
    port=8090
    while ! port_free "$port"; do port=$((port + 1)); [ "$port" -lt 8200 ] || die "no free port in 8090-8199"; done
  fi

  mkdir -p "$RUN"
  echo "$port" > "$PORTF"
  set -- --host "$HOST" --port "$port" --model "$dir" --static "$ROOT/deploy/demo" --samples "$ROOT/examples"
  [ -n "${ARC_THREADS:-}" ] && set -- "$@" --threads "$ARC_THREADS"
  [ -n "${ARC_LOOKAHEAD:-}" ] && set -- "$@" --lookahead "$ARC_LOOKAHEAD"
  [ -n "${ARC_HINDI:-}" ] && set -- "$@" --hindi "$ARC_HINDI"
  say "starting arc-serve on $HOST:$port (log: deploy/build/demo/arc-serve.log)"
  echo "---- $(date) arc-serve $*" >> "$LOG"
  nohup "$BIN" "$@" >> "$LOG" 2>&1 &
  echo $! > "$PIDF"
  i=0
  while [ $i -lt 240 ]; do
    curl -sf -o /dev/null --max-time 2 "http://$HOST:$port/v1/health/ready" && break
    running || { tail -20 "$LOG" >&2; rm -f "$PIDF"; die "arc-serve exited; see deploy/build/demo/arc-serve.log"; }
    sleep 0.5; i=$((i + 1))
  done
  running || die "arc-serve is not running; see $LOG"
  curl -sf -o /dev/null "http://$HOST:$port/v1/health/ready" || die "arc-serve did not get ready in 120 s; see $LOG"
  cat <<EOF

  Arc Transcriber v2 is running (pid $(cat "$PIDF")).
  Open  http://$HOST:$port/   and press the mic, or "stream a sample".
  Headless check (Node 22+):
    node deploy/demo/stream_wav.mjs examples/example_synth.wav --url ws://$HOST:$port/v1/realtime --names examples/example_names.json
  Stop: scripts/demo.sh stop

EOF
}

stop() {
  if running; then
    pid=$(cat "$PIDF"); kill "$pid"
    i=0; while kill -0 "$pid" 2>/dev/null && [ $i -lt 20 ]; do sleep 0.5; i=$((i + 1)); done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
    say "stopped pid $pid"
  else
    say "not running"
  fi
  rm -f "$PIDF"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) if running; then echo "running: pid $(cat "$PIDF"), $(url)"; else echo "not running"; exit 1; fi ;;
  logs) exec tail -f "$LOG" ;;
  *) echo "usage: $0 [start|stop|status|restart|logs]" >&2; exit 2 ;;
esac
