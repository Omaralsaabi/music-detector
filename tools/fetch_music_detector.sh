#!/bin/sh
# Fetches the music detector (FireRedVAD AED, Apache-2.0) into .models/music-detector (gitignored).
# The app bundles that folder (project.yml) and the MusiclessCore tests read it. bootstrap.sh runs
# this; it is idempotent and works offline once fetched.
#
# Pinned to FireRedTeam/FireRedVAD commit c30ec49e (2026-05-06): the ONNX export of the AED model
# (speech / singing / music per 10 ms frame) and its global CMVN stats. 2.4 MB in all.
set -eu

COMMIT=c30ec49e8cc69642b0ee65362eba11b9d11c6e54
BASE="https://raw.githubusercontent.com/FireRedTeam/FireRedVAD/$COMMIT/pretrained_models/onnx_models"
MODEL_SHA256=4ec27ccd86b16c38aec043215d5d2e528c07eb3b7bad8f14d636633166cff137
CMVN_SHA256=c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473

root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/.models/music-detector"
mkdir -p "$dir"

sha() { shasum -a 256 "$1" | awk '{print $1}'; }

fetch() {  # name sha256
  target="$dir/$1"
  if [ -f "$target" ] && [ "$(sha "$target")" = "$2" ]; then
    return 0
  fi
  printf 'music-detector: downloading %s\n' "$1"
  curl -fL --retry 3 --silent --show-error -o "$target.part" "$BASE/$1"
  if [ "$(sha "$target.part")" != "$2" ]; then
    rm -f "$target.part"
    printf 'music-detector: %s does not match its pinned SHA-256\n' "$1" >&2
    exit 1
  fi
  mv "$target.part" "$target"
}

fetch fireredvad_aed.onnx "$MODEL_SHA256"
fetch cmvn.ark "$CMVN_SHA256"
printf 'music-detector: FireRedVAD AED %s ready in .models/music-detector\n' "$(printf %.8s "$COMMIT")"
