#!/bin/bash
# Set up DORA v1.1 under <dora_home>: its code (commit 18d4ea9), environment, data (commit efeba8a), our records, and CPU
# checks.
set -euo pipefail
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/scripts/lib.sh"
geotenet_init
export HF_HUB_OFFLINE=0
DORA_REPO=https://github.com/Junjue-Wang/DORA
DORA_TAG=v1.1
DORA_COMMIT=18d4ea9cd20e2c35ccbfaa8923f5e6d385c7be12
# The Hugging Face data the results were produced with (tagged v1.1 then; upstream moved the tag to later task files).
DORA_HF_REPO=Kingdrone-Junjue/DORA
DORA_DATA_COMMIT=efeba8a11427eee78c5445f576501de7b1d78fb7
DORA_MANIFEST_SHA256=db113dd79b092bc69174a729f01cd01b34af8b8b16f265bb8daddbf9c0400bbc
ENV_PREFIX="$(env_prefix "$GEOTENET_ENV_DORA")"
PY="$ENV_PREFIX/bin/python"
step() { echo; echo "=== $(date -Is) $*"; }
mkdir -p "$DORA_HOME"

# The commit the results were produced with; it was tagged v1.1 then (upstream moved the tag to a later commit since).
step "DORA code $DORA_COMMIT ($DORA_TAG at the time) -> $DORA_CODE"
if [[ ! -d "$DORA_CODE/.git" ]]; then
    git clone "$DORA_REPO" "$DORA_CODE"
    git -C "$DORA_CODE" checkout -q "$DORA_COMMIT"
fi
commit="$(git -C "$DORA_CODE" rev-parse HEAD)"
[[ "$commit" == "$DORA_COMMIT" ]] || { echo "DORA code at $commit, expected $DORA_COMMIT (git -C $DORA_CODE checkout $DORA_COMMIT)" >&2; exit 1; }
echo "commit $commit"

step "environment $ENV_PREFIX"
pip_env() { env -u PYTHONPATH PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 "$PY" -m pip "$@"; }
if [[ ! -x "$PY" ]]; then
    # the conda layer of setup/envs/dora/environment.yml, from conda-forge only (as setup/setup_envs.sh makes the others)
    read -r -a SPECS <<< "$(awk '/^dependencies:/{d=1; next} d && /^  - /{sub(/^  - /, ""); printf "%s ", $0; next} d && /^[^ #]/{d=0}' "$ROOT/setup/envs/dora/environment.yml")"
    "$(command -v mamba || command -v conda)" create -y -p "$ENV_PREFIX" --override-channels -c conda-forge "${SPECS[@]}"
fi
read -r -a PIP_EXTRA <<< "${GEOTENET_PIP_ARGS:-}"
if ! env -u PYTHONPATH "$PY" -c "import torch, fastmcp, rasterio, langgraph, dora" 2>/dev/null; then
    pip_env install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cu128
    pip_env install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} -r "$DORA_CODE/requirements.txt"
    pip_env install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} -e "$DORA_CODE" --no-deps
fi
# requirements.txt replaces torch 2.11.0+cu128 by PyPI's torch 2.11.0 (CUDA 13.0: its cu13 nvidia-* / cuda-toolkit pins
# exclude the cu128 build) but keeps torchvision 0.26.0+cu128 (it satisfies the pin torchvision==0.26.0); torchvision
# then refuses to import ("compiled with different CUDA major versions") and the bridge fails; PyPI's torchvision
# 0.26.0 (CUDA 13.0, setup/envs/dora/requirements.txt) is installed instead.
if ! env -u PYTHONPATH "$PY" -c "import torch, torchvision" 2>/dev/null; then
    pip_env install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} --no-deps --force-reinstall torchvision==0.26.0
fi
env -u PYTHONPATH "$PY" -c "import torch, dora; print('torch', torch.__version__, '(CUDA', torch.version.cuda, ') | dora', dora.__file__)"
# The install above resolves DORA's requirements.txt; any package that does not come out at the version of the
# evaluation environment (setup/envs/dora/requirements.txt) is installed at that version, and the setup stops if the
# packages still differ.
freeze() { pip_env freeze 2>/dev/null | grep -v '^-e ' | sort -f > "$DORA_HOME/pip_freeze.txt"; }
same() { diff <(grep -v '^#' "$ROOT/setup/envs/dora/requirements.txt" | sort -f) "$DORA_HOME/pip_freeze.txt" > "$DORA_HOME/pip_freeze.diff"; }
freeze
if ! same; then
    mapfile -t PINS < <(grep '^< ' "$DORA_HOME/pip_freeze.diff" | cut -c3-)
    echo "installing ${#PINS[@]} package(s) at the versions of setup/envs/dora/requirements.txt: ${PINS[*]}"
    pip_env install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} --no-deps "${PINS[@]}"
    freeze
fi
if same; then
    echo "pip packages identical to setup/envs/dora/requirements.txt"
else
    echo "ERROR: pip packages differ from setup/envs/dora/requirements.txt (see $DORA_HOME/pip_freeze.diff)" >&2; exit 1
fi

step "DORA data $DORA_TAG (Hugging Face commit $DORA_DATA_COMMIT) -> $DORA_DATA"
mkdir -p "$DORA_DATA" "$DORA_HOME/cache"
manifest_ok() { [[ -f "$DORA_DATA/manifest.json" && "$(sha256sum < "$DORA_DATA/manifest.json" | cut -d' ' -f1)" == "$DORA_MANIFEST_SHA256" ]]; }
if manifest_ok && env -u PYTHONPATH "$PY" "$DORA_CODE/scripts/prepare_data.py" \
        --data-dir "$DORA_DATA" --verify-only ${DORA_VERIFY_ARGS:-} > "$DORA_HOME/verify_data.log" 2>&1; then
    echo "data present and verified against DORA's manifest"
else
    # prepare_data.py downloads the tag v1.1: the data at the commit above is downloaded first and given to it as a
    # local release copy (--source); it then adds the GVLM and RescueNet images and verifies every file
    parts=(tasks images)
    [[ " ${DORA_PREPARE_ARGS:-} " == *" --no-checkpoints "* ]] || parts+=(checkpoints)
    env -u PYTHONPATH HF_HUB_DOWNLOAD_TIMEOUT=60 "$PY" - "$DORA_HF_REPO" "$DORA_DATA_COMMIT" "$DORA_DATA" "${parts[@]}" <<'PYDL'
import sys, time
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
repo, revision, data_dir, *parts = sys.argv[1:]
for attempt in range(1, 6):
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=data_dir, max_workers=8,
                          allow_patterns=["manifest.json", "README.md", "LICENSE.md", *(f"{p}/*" for p in parts)])
        break
    except GatedRepoError:
        sys.exit(f"DORA on Hugging Face is gated: request access at https://huggingface.co/datasets/{repo}, "
                 "then log in with `hf auth login` (or set HF_TOKEN) and re-run")
    except Exception as e:  # dropped connections and timeouts: finished files are kept, the rest resumes
        if attempt == 5:
            raise
        print(f"  download interrupted ({type(e).__name__}: {e}); retrying ({attempt}/4)")
        time.sleep(10 * attempt)
PYDL
    manifest_ok || { echo "DORA manifest.json is not the one of commit $DORA_DATA_COMMIT" >&2; exit 1; }
    # shellcheck disable=SC2086
    env -u PYTHONPATH "$PY" "$DORA_CODE/scripts/prepare_data.py" --data-dir "$DORA_DATA" --source "$DORA_DATA" \
        --cache-dir "$DORA_HOME/cache" ${DORA_PREPARE_ARGS:-}
fi

export DORA_DATA DORA_CODE
step "DORA evaluator sanity (gold vs gold: every metric 1.0)"
(cd "$DORA_HOME" && env -u PYTHONPATH "$PY" "$DORA_CODE/scripts/evaluate.py" --sanity | tail -12)

step "bridge: DORA's tool list (CPU, no tool is run) = benchmarks/dora/bridge/tools.json"
mkdir -p "$DORA_HOME/bridge_check"
env -u PYTHONPATH -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA CUDA_VISIBLE_DEVICES="" "$PY" "$HERE/bridge/bridge.py" \
    --tmp "$DORA_HOME/bridge_check/tmp" --dump "$DORA_HOME/bridge_check/tools.json"
cmp "$DORA_HOME/bridge_check/tools.json" "$HERE/bridge/tools.json" \
    && echo "tool list identical to the one the DORA prompts were built from" \
    || { echo "DORA's tool list differs from benchmarks/dora/bridge/tools.json (the DORA tool catalogue)" >&2; exit 1; }

step "records -> $DORA_HOME/records"
env -u PYTHONPATH "$PY" "$HERE/records.py" --out "$DORA_HOME/records" --check-gold
mkdir -p "$DORA_HOME/map_cache"
step "setup done; run: geotenet eval --benchmark dora"
