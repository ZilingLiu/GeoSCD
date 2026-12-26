#!/usr/bin/env bash
# Download the authors' processed datasets and the public weights (resumable).
# Usage: fetch_data.sh <data folder> <weights folder> [PASLCD PSCD changesim]
# Without dataset names, only PASLCD (1.6 GB, used by the default demo) is fetched.
# VGGT-1B is CC BY-NC 4.0 (non-commercial use); SAM is Apache-2.0.
set -euo pipefail
data=${1:?data folder}
weights=${2:?weights folder}
shift 2
[ $# -gt 0 ] || set -- PASLCD
mkdir -p "$data" "$weights"

declare -A drive=(
  [PASLCD]=1jPaVioSOBlxOlNofoy_isc0SBfJG1Hi_
  [PSCD]=1l6Y_QhGVI1VJOROMpilCOEsOMWsPE-cB
  [changesim]=1zI1yLxOdfVq40NHbYppptYxTLRoMuWtV
)

get() { # url file size
  if [ -f "$2" ] && [ "$(stat -c %s "$2")" = "$3" ]; then return; fi
  curl -L --fail --retry 10 --retry-delay 10 -C - -o "$2" "$1"
  [ "$(stat -c %s "$2")" = "$3" ] || { echo "wrong size: $2" >&2; exit 1; }
}

declare -A size=([PASLCD]=1607064703 [PSCD]=211027722 [changesim]=1629391206)
for name in "$@"; do
  get "https://drive.usercontent.google.com/download?export=download&confirm=t&id=${drive[$name]}" \
    "$data/$name.zip" "${size[$name]}"
  unzip -q -n "$data/$name.zip" -d "$data"
done
get https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth "$weights/sam_vit_h.pth" 2564550879
get https://huggingface.co/facebook/VGGT-1B/resolve/860abec7937da0a4c03c41d3c269c366e82abdf9/model.pt \
  "$weights/model.pt" 5026874952
