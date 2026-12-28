#!/bin/bash
# Fetch the OpenEarthAgent test set into <data>/openearthagent: the 404 test images (MBZUAI/OpenEarthAgent), the 1,169
# test records and the per-record map-tool cache (mx297/GeoTENET-data). The building tables ship with the code.
set -euo pipefail
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/lib.sh"
geotenet_init
export HF_HUB_OFFLINE=0
# The agent env's huggingface-cli first: from huggingface_hub 1.0 on, a `huggingface-cli` found on PATH only prints
# that it is deprecated and exits 1.
HFCLI="$(p="$(env_prefix "$GEOTENET_ENV_AGENT")/bin/huggingface-cli"; [[ -x "$p" ]] && echo "$p" || command -v huggingface-cli || echo "$p")"
PY="$(env_python "$GEOTENET_ENV_AGENT")"
DATA_REV=v1.0     # tag of the dataset (the files are checked by sha256 below)
DEST="$DATA_DIR/openearthagent"
mkdir -p "$DEST"

# 404 test images from the benchmark's dataset (pinned revision)
"$HFCLI" download MBZUAI/OpenEarthAgent --repo-type dataset --revision e7174ddb960777ed8395393bc435c74596a6a20c \
    --include "test/*" --local-dir "$DEST"
# the 1,169 test records and the per-record map-tool cache (pinned revision)
"$HFCLI" download "$GEOTENET_DATA_REPO" openearthagent/test.json openearthagent/map_cache.zip --repo-type dataset \
    --revision "$DATA_REV" --local-dir "$DATA_DIR"
sha256sum --quiet -c - <<SUMS
e9ac65ac630eb57e697bcd532573f09836a7e76dcb8ab5f7045195251b3e2bf1  $DEST/test.json
42db0440b5da8e4da86cbed22bebbcbe72062de4abcb9d49e73b36cfcffcbd36  $DEST/map_cache.zip
SUMS
echo "test records and map-tool cache verified"
if [[ -L "$DEST/map_cache" ]]; then mv "$DEST/map_cache" "$DEST/map_cache.link.$(date +%s)"; fi   # an older layout
"$PY" -I -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$DEST/map_cache.zip" "$DEST"

images=$(find "$DEST/test" -type f \( -iname '*.jpg' -o -iname '*.png' -o -iname '*.tif' \) | wc -l)
echo "test images: $images (expected 404); map-tool cache files: $(ls "$DEST/map_cache" | wc -l) (expected 1415)"
