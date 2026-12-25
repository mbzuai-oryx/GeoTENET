#!/usr/bin/env bash
# Create the conda environments of the tools and servers (setup/envs/<key>/environment.yml + requirements.txt).
#   setup/setup_envs.sh [--only KEY[,KEY...]] [--force] [--dry-run] [--list]   KEY: vllm agent tools cd od det lae rex itc ocr
#   (+ cdbuild cdborder, the ChangeDetection building-table pre-pass: built with tools.change_detection: live or --only)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOTENET_ROOT="${GEOTENET_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if [[ "${GEOTENET_CONFIG_LOADED:-}" != 1 ]] && PYTHONPATH="$GEOTENET_ROOT" python3 -c "import geotenet.config" 2>/dev/null; then
    eval "$(PYTHONPATH="$GEOTENET_ROOT" python3 -m geotenet env)"
fi
ENVS_DIR="$GEOTENET_ROOT/setup/envs"
KEYS=(vllm agent tools cd od det lae rex itc ocr)
LIVE_KEYS=(cdbuild cdborder)   # tools.change_detection: live only
ALL_KEYS=("${KEYS[@]}" "${LIVE_KEYS[@]}")

DRY_RUN=0
FORCE=0
LIST=0
ONLY=""
FAILED=()

log()  { printf '[setup_envs] %s\n' "$*"; }
warn() { printf '[setup_envs] WARNING: %s\n' "$*" >&2; }
die()  { printf '[setup_envs] ERROR: %s\n' "$*" >&2; exit 1; }

usage() { sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# Print a command; run it unless --dry-run.
run() {
    printf '+'; printf ' %q' "$@"; printf '\n'
    if [[ $DRY_RUN -eq 0 ]]; then "$@"; fi
}
# Same, inside a directory.
run_in() {
    local dir="$1"; shift
    printf '+ (cd %q &&' "$dir"; printf ' %q' "$@"; printf ')\n'
    if [[ $DRY_RUN -eq 0 ]]; then (cd "$dir" && "$@"); fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) [[ $# -ge 2 ]] || die "--only needs a value"; ONLY="$2"; shift 2 ;;
        --only=*) ONLY="${1#*=}"; shift ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --list) LIST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

env_name() {
    case "$1" in
        vllm)      echo "${GEOTENET_ENV_VLLM:-geotenet-vllm}" ;;
        agent)     echo "${GEOTENET_ENV_AGENT:-geotenet-agent}" ;;
        tools)     echo "${GEOTENET_ENV_TOOLS:-geotenet-tools}" ;;
        cd)        echo "${GEOTENET_ENV_CD:-geotenet-cd}" ;;
        od)        echo "${GEOTENET_ENV_OD:-geotenet-od}" ;;
        det)       echo "${GEOTENET_ENV_DET:-geotenet-det}" ;;
        lae)       echo "${GEOTENET_ENV_LAE:-geotenet-lae}" ;;
        rex)       echo "${GEOTENET_ENV_REX:-geotenet-rex}" ;;
        itc)       echo "${GEOTENET_ENV_ITC:-geotenet-itc}" ;;
        ocr)       echo "${GEOTENET_ENV_OCR:-geotenet-ocr}" ;;
        cdbuild)   echo "${GEOTENET_ENV_CDBUILD:-geotenet-cdbuild}" ;;
        cdborder)  echo "${GEOTENET_ENV_CDBORDER:-geotenet-cdborder}" ;;
        *) die "unknown env key: $1" ;;
    esac
}
yml_of() { echo "$ENVS_DIR/$1/environment.yml"; }
req_of() { echo "$ENVS_DIR/$1/requirements.txt"; }

# ---------------------------------------------------------------- conda front end and env directory
if command -v mamba >/dev/null 2>&1; then
    CONDA_BIN="mamba"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="conda"
else
    CONDA_BIN=""
fi
if [[ -z "${GEOTENET_CONDA_ENVS:-}" ]]; then
    base=""
    if command -v conda >/dev/null 2>&1; then
        base="$(conda info --base 2>/dev/null || true)"
    elif [[ -n "$CONDA_BIN" ]]; then
        base="$("$CONDA_BIN" info --base 2>/dev/null || true)"
    fi
    [[ -n "$base" ]] || die "cannot find the conda base directory; set GEOTENET_CONDA_ENVS"
    GEOTENET_CONDA_ENVS="$base/envs"
fi
prefix_of() { echo "$GEOTENET_CONDA_ENVS/$(env_name "$1")"; }
marker_of() { echo "$(prefix_of "$1")/.geotenet-setup-complete"; }

spec_hash() {
    cat "$(yml_of "$1")" "$(req_of "$1")" | sha256sum | cut -d' ' -f1
}

state_of() {
    local p; p="$(prefix_of "$1")"
    if [[ -f "$(marker_of "$1")" ]]; then echo "complete"
    elif [[ -d "$p" ]]; then echo "partial"
    else echo "missing"; fi
}

# ---------------------------------------------------------------- selection
resolve_key() {
    local want="$1" k
    for k in "${ALL_KEYS[@]}"; do
        if [[ "$want" == "$k" || "$want" == "geotenet-$k" || "$want" == "$(env_name "$k")" ]]; then
            echo "$k"; return 0
        fi
    done
    die "unknown env '$want' (known: ${ALL_KEYS[*]})"
}
SELECTED=()
if [[ -n "$ONLY" ]]; then
    IFS=',' read -r -a wanted <<< "$ONLY"
    picked=" "
    for w in "${wanted[@]}"; do
        [[ -n "$w" ]] || continue
        k="$(resolve_key "$w")"
        picked+="$k "
    done
    for k in "${ALL_KEYS[@]}"; do
        if [[ "$picked" == *" $k "* ]]; then SELECTED+=("$k"); fi
    done
    [[ ${#SELECTED[@]} -gt 0 ]] || die "--only selected nothing"
elif [[ "${GEOTENET_CD_MODE:-cache}" == live ]]; then
    SELECTED=("${ALL_KEYS[@]}")
else
    SELECTED=("${KEYS[@]}")
fi

if [[ $LIST -eq 1 ]]; then
    printf '%-10s %-22s %-9s %s\n' KEY ENV STATE PREFIX
    for k in "${ALL_KEYS[@]}"; do
        printf '%-10s %-22s %-9s %s\n' "$k" "$(env_name "$k")" "$(state_of "$k")" "$(prefix_of "$k")"
    done
    printf '\n%s: only with tools.change_detection: live (or --only)\n' "${LIVE_KEYS[*]}"
    printf '\nspecs: %s/<key>/environment.yml + requirements.txt\n' "$ENVS_DIR"
    exit 0
fi

[[ -n "$CONDA_BIN" ]] || die "neither mamba nor conda found on PATH"
read -r -a PIP_EXTRA <<< "${GEOTENET_PIP_ARGS:-}"

# ---------------------------------------------------------------- generic steps
# Conda layer: the dependency list of setup/envs/<key>/environment.yml, solved from conda-forge only.
create_conda_layer() {
    local key="$1" prefix yml specs
    prefix="$(prefix_of "$key")"; yml="$(yml_of "$key")"
    [[ -f "$yml" ]] || die "missing spec $yml"
    if [[ -d "$prefix/conda-meta" ]]; then
        log "$key: conda layer already present in $prefix"
        return 0
    fi
    specs="$(awk '/^dependencies:/{d=1; next} d && /^  - /{sub(/^  - /, ""); print; next} d && /^[^ #]/{d=0}' "$yml")"
    [[ -n "$specs" ]] || die "no dependencies found in $yml"
    local listfile
    if [[ $DRY_RUN -eq 1 ]]; then
        listfile="<specs of $(basename "$yml")>"
    else
        listfile="$(mktemp "${TMPDIR:-/tmp}/geotenet-$key-conda.XXXXXX")"
        printf '%s\n' "$specs" > "$listfile"
    fi
    run "$CONDA_BIN" create -y -p "$prefix" --override-channels -c conda-forge --file "$listfile"
    [[ $DRY_RUN -eq 1 ]] || rm -f "$listfile"
}

pip_env() {  # pip with a clean environment (no user site, no PYTHONPATH)
    local py="$1"; shift
    run env -u PYTHONPATH PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=false PIP_DISABLE_PIP_VERSION_CHECK=1 \
        "$py" -m pip "$@"
}

# Pip layer: complete pinned list, no dependency resolution (exactly the packages of the evaluation env).
install_pip_layer() {
    local key="$1" py req
    py="$(prefix_of "$key")/bin/python"; req="$(req_of "$key")"
    [[ -f "$req" ]] || die "missing spec $req"
    pip_env "$py" install --no-deps ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} -r "$req"
}

# Re-install one pinned package last (its files must win over another package that ships the same files).
reinstall_last() {
    local key="$1" pkg="$2" py req ver
    py="$(prefix_of "$key")/bin/python"; req="$(req_of "$key")"
    ver="$(grep -iE "^${pkg}==" "$req" | head -n1 | cut -d= -f3 || true)"
    [[ -n "$ver" ]] || return 0
    local idx=()
    while read -r url; do idx+=(--extra-index-url "$url"); done < <(awk '/^--extra-index-url /{print $2}' "$req")
    pip_env "$py" install --no-deps --force-reinstall ${idx[@]+"${idx[@]}"} ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} "${pkg}==${ver}"
}

# conda-forge QGIS puts its python package in <prefix>/share/qgis/python and adds it to PYTHONPATH only in its
# activation script. The evaluation started workers with `conda run`; a .pth file gives the same sys.path when
# <prefix>/bin/python is called directly.
add_qgis_pth() {
    local key="$1" prefix py site
    prefix="$(prefix_of "$key")"; py="$prefix/bin/python"
    if [[ $DRY_RUN -eq 1 ]]; then
        log "$key: would write <site-packages>/geotenet-qgis.pth -> $prefix/share/qgis/python{,/plugins}"
        return 0
    fi
    site="$(env -u PYTHONPATH "$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    [[ -d "$prefix/share/qgis/python/qgis" ]] || die "$key: QGIS python package not found under $prefix/share/qgis/python"
    printf '%s\n%s\n' "$prefix/share/qgis/python" "$prefix/share/qgis/python/plugins" > "$site/geotenet-qgis.pth"
    log "$key: wrote $site/geotenet-qgis.pth"
}

# NLTK data used by LAE-DINO's mmdet (word_tokenize / pos_tag with nltk 3.9.4).
setup_nltk_data() {
    local key="$1" py dir
    py="$(prefix_of "$key")/bin/python"
    dir="${NLTK_DATA:-$HOME/nltk_data}"
    dir="${dir%%:*}"   # first entry if NLTK_DATA is a list
    if [[ $FORCE -eq 0 && -d "$dir/tokenizers/punkt_tab" && -d "$dir/taggers/averaged_perceptron_tagger_eng" ]]; then
        log "$key: NLTK data already in $dir"
        return 0
    fi
    run env -u PYTHONPATH PYTHONNOUSERSITE=1 "$py" -m nltk.downloader -d "$dir" punkt_tab averaged_perceptron_tagger_eng
}

# GroundingDINO's compiled op (groundingdino._C) for the geotenet-det python/torch, built in place into
# third_party/groundingdino/ from its csrc (same sources and flags as upstream IDEA-Research/GroundingDINO setup.py).
build_groundingdino_ops() {
    local key="$1" py gd csrc cuda_home arch tmp
    py="$(prefix_of "$key")/bin/python"
    gd="$GEOTENET_ROOT/third_party/groundingdino"
    csrc="$gd/models/GroundingDINO/csrc"
    if [[ ! -f "$csrc/vision.cpp" ]]; then
        [[ $DRY_RUN -eq 1 ]] || die "GroundingDINO sources not found at $csrc (run: geotenet setup --only third_party)"
        warn "GroundingDINO sources not found at $csrc (dry run: continuing)"
    fi
    if [[ $FORCE -eq 0 ]] && compgen -G "$gd/_C*.so" >/dev/null; then
        log "$key: $(basename "$(compgen -G "$gd/_C*.so" | head -n1)") already built in third_party/groundingdino"
        return 0
    fi
    cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    if [[ $DRY_RUN -eq 0 && ! -x "$cuda_home/bin/nvcc" ]]; then
        die "nvcc not found in CUDA_HOME=$cuda_home (install a CUDA 12.x toolkit or set CUDA_HOME)"
    fi
    arch="${TORCH_CUDA_ARCH_LIST:-}"
    if [[ -z "$arch" && $DRY_RUN -eq 0 ]]; then
        arch="$(env -u PYTHONPATH "$py" -c 'import torch
caps = sorted({torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}) if torch.cuda.is_available() else []
print(";".join("%d.%d" % c for c in caps))' 2>/dev/null || true)"
    fi
    if [[ -z "$arch" ]]; then
        arch="9.0"
        warn "no TORCH_CUDA_ARCH_LIST and no visible GPU: building GroundingDINO _C for sm_90 (H100/H200) only"
    fi
    if [[ $DRY_RUN -eq 1 ]]; then tmp="<tmpdir>"; else tmp="$(mktemp -d "${TMPDIR:-/tmp}/geotenet-gdino.XXXXXX")"; fi
    log "$key: building groundingdino._C (CUDA_HOME=$cuda_home, TORCH_CUDA_ARCH_LIST=$arch)"
    if [[ $DRY_RUN -eq 0 ]]; then
        cat > "$tmp/setup.py" <<'PYEOF'
# Generated by setup/setup_envs.sh: builds groundingdino._C exactly like upstream GroundingDINO's setup.py
# (sources vision.cpp + one directory level of *.cpp / *.cu, WITH_CUDA, the same nvcc flags), always with CUDA.
import glob
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

csrc = os.environ["GEOTENET_GDINO_CSRC"]
sources = [os.path.join(csrc, "vision.cpp")] + glob.glob(os.path.join(csrc, "**", "*.cpp"))
sources += glob.glob(os.path.join(csrc, "**", "*.cu")) + glob.glob(os.path.join(csrc, "*.cu"))
setup(
    name="geotenet_groundingdino_ops",
    ext_modules=[CUDAExtension(
        "groundingdino._C",
        sources,
        include_dirs=[csrc],
        define_macros=[("WITH_CUDA", None)],
        extra_compile_args={"cxx": [], "nvcc": [
            "-DCUDA_HAS_FP16=1",
            "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__",
            "-D__CUDA_NO_HALF2_OPERATORS__",
        ]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
PYEOF
        mkdir -p "$tmp/groundingdino"   # build_ext --inplace copies the .so into <cwd>/groundingdino/
    fi
    run_in "$tmp" env -u PYTHONPATH PYTHONNOUSERSITE=1 CUDA_HOME="$cuda_home" TORCH_CUDA_ARCH_LIST="$arch" \
        GEOTENET_GDINO_CSRC="$csrc" "$py" setup.py build_ext --inplace
    if [[ $DRY_RUN -eq 0 ]]; then
        compgen -G "$tmp/groundingdino/_C*.so" >/dev/null || die "$key: build produced no _C*.so"
        rm -f "$gd"/_C*.so
        cp "$tmp"/groundingdino/_C*.so "$gd/"
        rm -rf "$tmp"
    else
        run cp "$tmp/groundingdino/_C.<abi>.so" "$gd/"
    fi
    run env -u PYTHONPATH PYTHONNOUSERSITE=1 "$py" -c \
        "import sys; sys.path.insert(0, sys.argv[1]); import torch; from groundingdino import _C; print('groundingdino._C OK:', _C.__file__)" \
        "$GEOTENET_ROOT/third_party"
}

# Import check of the main packages of an env (CPU only).
smoke_test() {
    local key="$1" code="$2" py
    py="$(prefix_of "$key")/bin/python"
    if [[ $DRY_RUN -eq 1 ]]; then
        run "$py" -c "$code"
        return 0
    fi
    log "$key: import check"
    if ! env -u PYTHONPATH PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= "$py" -c "$code"; then
        warn "$key: import check failed"
        return 1
    fi
}

# Shared skeleton: skip if complete, (re)create, run the env-specific steps, write the marker.
begin_env() {
    local key="$1" prefix marker
    prefix="$(prefix_of "$key")"; marker="$(marker_of "$key")"
    log "=== $key -> $(env_name "$key") ($prefix)"
    if [[ $FORCE -eq 1 && -d "$prefix" ]]; then
        [[ -n "$prefix" && "$prefix" != "/" && ( -d "$prefix/conda-meta" || -x "$prefix/bin/python" ) ]] \
            || die "refusing to delete $prefix (does not look like a conda env)"
        run "$CONDA_BIN" remove -y --all -p "$prefix" || true
        if [[ -e "$prefix" ]]; then run rm -rf -- "$prefix"; fi
    fi
    if [[ $FORCE -eq 0 && -f "$marker" ]]; then
        if [[ "$(cat "$marker")" != "$(spec_hash "$key")" ]]; then
            warn "$key: env exists but its spec files changed since it was built; use --force to re-create it"
        fi
        log "$key: already complete, skipping env creation (use --force to re-create)"
        return 1
    fi
    if [[ -d "$prefix" ]]; then log "$key: resuming a partial env"; fi
    return 0
}
finish_env() {
    local key="$1"
    if [[ $DRY_RUN -eq 0 ]]; then spec_hash "$key" > "$(marker_of "$key")"; fi
    log "$key: done"
}
standard_env() {  # conda layer + pip layer
    create_conda_layer "$1"
    install_pip_layer "$1"
}

# ---------------------------------------------------------------- one function per env
setup_vllm() {
    if begin_env vllm; then
        standard_env vllm
        smoke_test vllm "import torch, vllm, flashinfer, transformers, fastapi, uvicorn, requests, PIL, timm, hydra, iopath, pycocotools, qwen_vl_utils; print('vllm', vllm.__version__, 'torch', torch.__version__)" \
            || { FAILED+=(vllm); return 0; }
        finish_env vllm
    fi
}

setup_agent() {
    if begin_env agent; then
        standard_env agent
        add_qgis_pth agent
        smoke_test agent "import torch, accelerate, openai, datasets, geopandas, osmnx, math_verify; from qgis.core import Qgis; print('qgis', Qgis.QGIS_VERSION, 'torch', torch.__version__)" \
            || { FAILED+=(agent); return 0; }
        finish_env agent
    fi
}

setup_tools() {
    if begin_env tools; then
        standard_env tools
        reinstall_last tools opencv-python-headless
        add_qgis_pth tools
        smoke_test tools "import torch, cv2, fastapi, uvicorn, rasterio, osmnx, geopandas, ee, matplotlib, contextily, hydra, iopath;from qgis.core import Qgis; print('qgis', Qgis.QGIS_VERSION, 'cv2', cv2.__version__)" \
            || { FAILED+=(tools); return 0; }
        finish_env tools
    fi
}

setup_cd() {
    if begin_env cd; then
        standard_env cd
        smoke_test cd "import torch, torchvision, transformers, peft, fastapi, uvicorn, cv2; print('torch', torch.__version__, 'transformers', transformers.__version__)" \
            || { FAILED+=(cd); return 0; }
        finish_env cd
    fi
}

setup_od() {
    if begin_env od; then
        standard_env od
        smoke_test od "import torch, mmcv, mmengine, nltk, transformers, fastapi; from mmcv.ops import nms, MultiScaleDeformableAttention; print('mmcv', mmcv.__version__, 'mmengine', mmengine.__version__)" \
            || { FAILED+=(od); return 0; }
        finish_env od
    fi
    setup_nltk_data od
}

setup_det() {
    if begin_env det; then
        standard_env det
        reinstall_last det opencv-python-headless
        smoke_test det "import torch, torchvision, transformers, timm, cv2, supervision, sahi; print('torch', torch.__version__)" \
            || { FAILED+=(det); return 0; }
        finish_env det
    fi
    build_groundingdino_ops det
}

setup_lae() {
    if begin_env lae; then
        standard_env lae
        smoke_test lae "import torch, mmcv, mmengine, nltk, sahi, transformers; from mmcv.ops import nms, MultiScaleDeformableAttention; print('mmcv', mmcv.__version__)" \
            || { FAILED+=(lae); return 0; }
        finish_env lae
    fi
    setup_nltk_data lae
}

setup_rex() {
    if begin_env rex; then
        standard_env rex
        reinstall_last rex opencv-python-headless
        smoke_test rex "import torch, transformers, qwen_vl_utils, decord, sahi; print('transformers', transformers.__version__)" \
            || { FAILED+=(rex); return 0; }
        finish_env rex
    fi
}

setup_itc() {
    if begin_env itc; then
        standard_env itc
        reinstall_last itc opencv-python-headless
        smoke_test itc "import torch, open_clip, clip, transformers, timm; print('open_clip', open_clip.__version__)" \
            || { FAILED+=(itc); return 0; }
        finish_env itc
    fi
}

setup_ocr() {
    if begin_env ocr; then
        standard_env ocr
        smoke_test ocr "import torch, torchvision, transformers, accelerate; print('torch', torch.__version__, 'transformers', transformers.__version__)" \
            || { FAILED+=(ocr); return 0; }
        finish_env ocr
    fi
}

# ChangeDetection building tables (tools.change_detection: live; geotenet/tools/cd_tables/build.py). Stages 1, 2 and 5:
# xView2 1st / 2nd place on torch 2.11 (CUDA 13.0).
setup_cdbuild() {
    if begin_env cdbuild; then
        standard_env cdbuild
        smoke_test cdbuild "import torch, torchvision, cv2, scipy, skimage, pandas, pretrainedmodels, efficientnet_pytorch, tqdm; print('torch', torch.__version__, 'skimage', skimage.__version__)" \
            || { FAILED+=(cdbuild); return 0; }
        finish_env cdbuild
    fi
}

# Stage 3: dinov3-hot (onnxruntime-gpu with the pip CUDA 13 / cuDNN 9 libraries).
setup_cdborder() {
    if begin_env cdborder; then
        standard_env cdborder
        smoke_test cdborder "import onnxruntime, cv2, numpy, torch; print('onnxruntime', onnxruntime.__version__, onnxruntime.get_available_providers())" \
            || { FAILED+=(cdborder); return 0; }
        finish_env cdborder
    fi
}

# ---------------------------------------------------------------- main
log "GEOTENET_ROOT=$GEOTENET_ROOT"
log "GEOTENET_CONDA_ENVS=$GEOTENET_CONDA_ENVS (front end: $CONDA_BIN)"
[[ $DRY_RUN -eq 0 ]] || log "dry run: commands are printed, not executed"
for key in "${SELECTED[@]}"; do
    "setup_$key"
done
if [[ ${#FAILED[@]} -gt 0 ]]; then
    die "import check failed for: ${FAILED[*]} (fix the cause and re-run; finished steps are skipped)"
fi
log "all selected envs are ready"
