#!/bin/sh
# Download a model bundle listed in models/NAME.json into ${ARC_MODEL_HOME:-~/.cache/arc}/NAME and check every file's
# sha256. Resumable: run it again after an interruption and it carries on; files already downloaded and verified are
# skipped. Prints the model folder on stdout (progress goes to stderr). Dropbox links need no account; the Hugging Face
# links (huggingface.co/WhissleAI/arc-transcriber, a gated repo: accept its terms once on the model page) need a token in
# HF_TOKEN (or the one `hf auth login` saved), sent only to huggingface.co.
#
#   scripts/fetch_model.sh at2-v2-int8          # Arc Transcriber v2, int8 (22 files, 1.63 GB)
#   scripts/fetch_model.sh at2-full             # 1step Arc Full (Hugging Face, full/)
#   scripts/fetch_model.sh at2-mini             # 1step Arc Mini (Hugging Face, mini/)
#   scripts/fetch_model.sh --list               # the models in models/
#   scripts/fetch_model.sh --dir at2-v2-int8    # print where it goes, download nothing
#
# Env: ARC_MODEL_HOME (default ~/.cache/arc), ARC_FETCH_REVERIFY=1 (re-hash files already verified).
# Needs: POSIX sh, curl, and sha256sum (Linux) or shasum (macOS).
# Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE and MODEL_NOTICE.md.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
REGDIR=$(cd "$HERE/../models" && pwd)
HOME_DIR=${ARC_MODEL_HOME:-${HOME:?}/.cache/arc}

die() { echo "fetch_model: $*" >&2; exit 1; }
say() { echo "$*" >&2; }

usage() {
  say "usage: $0 NAME | --list | --dir NAME"
  say "models:"; list >&2
  exit 2
}
list() { for f in "$REGDIR"/*.json; do [ -f "$f" ] && echo "  $(basename "$f" .json)"; done; }

[ $# -ge 1 ] || usage
ONLY_DIR=0
case "$1" in
  --list) list; exit 0 ;;
  --dir) [ $# -ge 2 ] || usage; ONLY_DIR=1; NAME=$2 ;;
  -h|--help) usage ;;
  *) NAME=$1 ;;
esac
case "$NAME" in
  ''|*[!A-Za-z0-9._-]*|.*) die "bad model name '$NAME'" ;;
esac
REG="$REGDIR/$NAME.json"
[ -f "$REG" ] || { say "fetch_model: no model '$NAME' in models/; available:"; list >&2; exit 2; }
DEST="$HOME_DIR/$NAME"
if [ "$ONLY_DIR" = 1 ]; then echo "$DEST"; exit 0; fi

command -v curl >/dev/null 2>&1 || die "curl is required"
if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | awk '{print $1}'; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | awk '{print $1}'; }
else
  die "sha256sum or shasum is required"
fi
fsize() { wc -c < "$1" | tr -d ' '; }

# the Hugging Face token for the gated repo: HF_TOKEN, else the file `hf auth login` writes; passed to curl in a header
# file (never on the command line)
HF_TOK=${HF_TOKEN:-}
if [ -z "$HF_TOK" ]; then
  f="${HF_HOME:-${HOME:?}/.cache/huggingface}/token"
  [ -f "$f" ] && HF_TOK=$(cat "$f")
fi

mkdir -p "$DEST"
LOCK="$DEST/.fetch.lock"
mkdir "$LOCK" 2>/dev/null || die "another fetch of $NAME is running (if not, remove $LOCK)"
LIST=$(mktemp "${TMPDIR:-/tmp}/arcfetch.XXXXXX")
HDR=$(mktemp "${TMPDIR:-/tmp}/arcfetch.XXXXXX")
chmod 600 "$HDR"
[ -n "$HF_TOK" ] && printf 'Authorization: Bearer %s\n' "$HF_TOK" > "$HDR"
trap 'rm -rf "$LOCK" "$LIST" "$HDR"' EXIT
trap 'exit 130' INT TERM

# models/NAME.json: one file per line, keys in the order path, size, sha256, url
sed -n 's/.*"path": *"\([^"]*\)", *"size": *\([0-9][0-9]*\), *"sha256": *"\([0-9a-f]\{64\}\)", *"url": *"\([^"]*\)".*/\1 \2 \3 \4/p' "$REG" > "$LIST"
N=$(wc -l < "$LIST" | tr -d ' ')
[ "$N" -gt 0 ] || die "no files listed in $REG"
TOTAL=$(awk '{s += $2} END {printf "%.2f", s / 1e9}' "$LIST")

STAMP="$DEST/.verified"
touch "$STAMP"
rm -f "$DEST/.complete"

CURL_RETRY="--retry 5 --retry-delay 2 --connect-timeout 20"
curl --help all 2>/dev/null | grep -q -- '--retry-all-errors' && CURL_RETRY="$CURL_RETRY --retry-all-errors"
if [ -t 2 ]; then CURL_PROGRESS="--progress-bar"; else CURL_PROGRESS="-sS"; fi

say "fetching $NAME ($N files, $TOTAL GB) into $DEST"
i=0
while read -r path size sum url; do
  i=$((i + 1))
  case "$path" in /*|*..*) die "unsafe path in registry: $path" ;; esac
  out="$DEST/$path"
  part="$out.part"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && [ "$(fsize "$out")" = "$size" ]; then
    if [ "${ARC_FETCH_REVERIFY:-0}" != 1 ] && grep -qx "$sum  $path" "$STAMP"; then
      say "[$i/$N] $path: ok (verified before)"; continue
    fi
    if [ "$(sha256 "$out")" = "$sum" ]; then
      grep -qx "$sum  $path" "$STAMP" || echo "$sum  $path" >> "$STAMP"
      say "[$i/$N] $path: ok"; continue
    fi
    say "[$i/$N] $path: present but its sha256 does not match; downloading again"
    rm -f "$out"
  fi
  fresh=0
  while :; do
    tries=0
    while :; do
      have=0; [ -f "$part" ] && have=$(fsize "$part")
      [ "$have" -gt "$size" ] && { rm -f "$part"; have=0; }
      [ "$have" = "$size" ] && break
      [ "$have" -gt 0 ] && say "[$i/$N] $path: resuming at $have of $size bytes" || say "[$i/$N] $path: $size bytes"
      case "$url" in
        https://huggingface.co/*)
          [ -s "$HDR" ] || die "$path: the Hugging Face repo is gated: set HF_TOKEN (or run 'hf auth login') after accepting its terms"
          # shellcheck disable=SC2086
          curl -fL $CURL_RETRY $CURL_PROGRESS -H @"$HDR" -C - -o "$part" "$url" </dev/null || : ;;
        *)
          # shellcheck disable=SC2086
          curl -fL $CURL_RETRY $CURL_PROGRESS -C - -o "$part" "$url" </dev/null || : ;;
      esac
      [ -f "$part" ] && [ "$(fsize "$part")" = "$size" ] && break
      tries=$((tries + 1))
      [ "$tries" -lt 4 ] || die "$path: download failed after $tries attempts (run the script again to resume)"
      say "[$i/$N] $path: incomplete, retrying ($tries)"; sleep 3
    done
    got=$(sha256 "$part")
    [ "$got" = "$sum" ] && break
    rm -f "$part"
    if [ "$fresh" = 1 ]; then
      die "$path: sha256 mismatch after a clean download
  expected $sum
  got      $got
  The link may serve a different file than models/$NAME.json lists; nothing was installed for this file."
    fi
    say "[$i/$N] $path: sha256 mismatch (expected $sum, got $got); downloading again from scratch"
    fresh=1
  done
  mv -f "$part" "$out"
  echo "$sum  $path" >> "$STAMP"
  say "[$i/$N] $path: verified"
done < "$LIST"

# every listed file is present and verified: mark the folder complete (arc-serve --model NAME looks for this)
cp "$REG" "$DEST/.registry.json"
touch "$DEST/.complete"
say "done: $NAME verified ($N files) in $DEST"
echo "$DEST"
