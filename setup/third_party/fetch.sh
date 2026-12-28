#!/bin/bash
# Fetch the third-party code at pinned upstream commits (Grounding DINO, SAM 2 and LAE-DINO with the small fixes in
# patches/; SAM 3, Rex-Omni, ITC-OVAD and qwen-vl-utils unmodified) and check every file against fetched.sha256.
# With tools.change_detection: live in the configuration, also the xView2 1st and 2nd place code (unmodified; the
# building-table pre-pass, geotenet/tools/cd_tables); `fetch.sh --only-cd` fetches only that.
set -euo pipefail
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder: fetched.sha256, patches/
T="$(cd "$HERE/../.." && pwd)/third_party"            # where the code goes (untracked)
mkdir -p "$T"
export GEOTENET_FETCH_SUMS="$HERE/fetched.sha256"
SRC="$T/_src"
mkdir -p "$SRC"
if [[ "${GEOTENET_CONFIG_LOADED:-}" != 1 ]] && PYTHONPATH="$T/.." python3 -c "import geotenet.config" 2>/dev/null; then
    eval "$(PYTHONPATH="$T/.." python3 -m geotenet env)"
fi

clone() {   # clone <name> <url> <commit>
    local dir="$SRC/$1"
    if [[ ! -d "$dir/.git" ]]; then
        git clone --quiet --filter=blob:none --no-checkout "$2" "$dir"
    fi
    git -C "$dir" fetch --quiet origin "$3" 2>/dev/null || true
    git -C "$dir" -c advice.detachedHead=false checkout --quiet "$3"
}

# xView2 1st place (the localisation and damage predict scripts and their models) and 2nd place (the localisation
# models and configs): the files listed in fetched.sha256, run as published (geotenet/tools/cd_tables/build.py).
fetch_cd() {
    clone xView2_first_place https://github.com/DIUx-xView/xView2_first_place.git 8c70776cd900e215d03e3efc54a330a46cd67171
    clone xview2_solution https://github.com/selimsef/xview2_solution.git 5d0caba9c7a9c2707565a189f1a091c86d26b546
    rm -rf "$T/xview2_first_place" "$T/xview2_second_place"
    python3 - "$SRC" "$T" <<'PY'
import os, shutil, sys
src, t = sys.argv[1], sys.argv[2]
upstream = {"xview2_first_place": "xView2_first_place", "xview2_second_place": "xview2_solution"}
for line in open(os.environ["GEOTENET_FETCH_SUMS"]):
    path = line.split("  ", 1)[1].strip()
    folder, _, rel = path.partition("/")
    if folder in upstream:
        os.makedirs(os.path.dirname(os.path.join(t, path)), exist_ok=True)
        shutil.copy2(os.path.join(src, upstream[folder], rel), os.path.join(t, path))
PY
}
CD_FILES='^[0-9a-f]{64}  xview2_(first|second)_place/'
if [[ "${1:-}" == --only-cd ]]; then
    fetch_cd
    cd "$T"
    grep -E "$CD_FILES" "$HERE/fetched.sha256" | sha256sum --quiet -c -
    echo "third_party: xview2_first_place, xview2_second_place fetched and verified"
    [[ "${KEEP_SRC:-0}" == 1 ]] || rm -rf "$SRC"
    exit 0
fi

clone sam3 https://github.com/facebookresearch/sam3.git 660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7
clone Rex-Omni https://github.com/IDEA-Research/Rex-Omni.git 6508981c1e0c3fbb2dbe7b962a4bb745005f3e2e
clone ITC-OVAD https://github.com/GT-Wei/ITC-OVAD.git a9cf52850fead3447c6a9c8ae1c00634a088e4cf
clone GroundingDINO https://github.com/IDEA-Research/GroundingDINO.git 856dde20aee659246248e20734ef9ba5214f5e44
clone sam2 https://github.com/facebookresearch/sam2.git 2b90b9f5ceec907a1c18123530e92e794ad901a4
clone LAE-DINO https://github.com/jaychempan/LAE-DINO.git 44726020759dd5e72fd05d5e5c1059619ead2284

# Grounding DINO, SAM 2 and LAE-DINO: the files listed in fetched.sha256, copied from the upstream package folder (the
# licences from where upstream keeps them), then patches/<folder>.patch. A compiled groundingdino._C is kept.
KEEP="$(mktemp -d)"
cp "$T"/groundingdino/_C*.so "$KEEP"/ 2>/dev/null || true
rm -rf "$T/groundingdino" "$T/sam2" "$T/mmdetection_lae"
python3 - "$SRC" "$T" <<'PY'
import os, shutil, sys
src, t = sys.argv[1], sys.argv[2]
upstream = {"groundingdino": ("GroundingDINO/groundingdino", {"LICENSE": "GroundingDINO/LICENSE"}),
            "sam2": ("sam2/sam2", {"LICENSE": "sam2/LICENSE", "LICENSE_cctorch": "sam2/LICENSE_cctorch"}),
            "mmdetection_lae": ("LAE-DINO/mmdetection_lae", {"LICENSE_LAE-DINO": "LAE-DINO/LICENSE",
                                                             "LICENSE_mmdetection": "LAE-DINO/mmdetection_lae/LICENSE"})}
for line in open(os.environ["GEOTENET_FETCH_SUMS"]):
    path = line.split("  ", 1)[1].strip()
    folder, _, rel = path.partition("/")
    if folder not in upstream:
        continue
    package, licences = upstream[folder]
    source = os.path.join(src, licences[rel] if rel in licences else os.path.join(package, rel))
    if os.path.isfile(source):          # files the patch creates are not upstream
        os.makedirs(os.path.dirname(os.path.join(t, path)), exist_ok=True)
        shutil.copy2(source, os.path.join(t, path))
PY
for folder in groundingdino sam2 mmdetection_lae; do
    (cd "$T/$folder" && git apply -p1 "$HERE/patches/$folder.patch")
done
cp "$KEEP"/_C*.so "$T/groundingdino/" 2>/dev/null || true
rm -rf "$KEEP"

rm -rf "$T/sam3" "$T/rex_omni" "$T/itc_native" "$T/qwen_vl_utils"
cp -r "$SRC/sam3/sam3" "$T/sam3"
cp "$SRC/sam3/LICENSE" "$T/sam3/LICENSE"
cp -r "$SRC/Rex-Omni/rex_omni" "$T/rex_omni"
cp "$SRC/Rex-Omni/LICENSE" "$T/rex_omni/LICENSE"
mkdir -p "$T/itc_native"
(cd "$SRC/ITC-OVAD" && git archive HEAD) | tar -x -C "$T/itc_native"

python3 -m pip download --quiet --no-deps --only-binary=:all: --dest "$SRC/pypi" "qwen-vl-utils==0.0.14"
python3 - "$SRC/pypi" "$T" <<'PY'
import glob, sys, zipfile
wheel = glob.glob(sys.argv[1] + "/qwen_vl_utils-0.0.14-*.whl")[0]
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if name.startswith("qwen_vl_utils/"):
            archive.extract(name, sys.argv[2])
PY

if [[ "${GEOTENET_CD_MODE:-cache}" == live ]]; then
    fetch_cd
fi

cd "$T"
if [[ "${GEOTENET_CD_MODE:-cache}" == live ]]; then
    sha256sum --quiet -c "$HERE/fetched.sha256"
    echo "third_party: groundingdino, sam2, mmdetection_lae, sam3, rex_omni, itc_native, qwen_vl_utils, xview2_first_place, xview2_second_place fetched and verified"
else   # a mismatch stops the script
    grep -vE "$CD_FILES" "$HERE/fetched.sha256" | sha256sum --quiet -c -
    echo "third_party: groundingdino, sam2, mmdetection_lae, sam3, rex_omni, itc_native, qwen_vl_utils fetched and verified"
fi
[[ "${KEEP_SRC:-0}" == 1 ]] || rm -rf "$SRC"   # the clones are not needed at run time
