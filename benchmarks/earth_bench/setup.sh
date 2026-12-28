#!/bin/bash
# Set up Earth-Bench: Earth-Agent's code (patched), the data, the Earth environments and the live perception models.
#   bash benchmarks/earth_bench/setup.sh [STEP ...]     STEP: repo code envs data weights check (default: all)
set -euo pipefail
case "${1:-}" in -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../scripts/lib.sh"
geotenet_init
STEPS=("$@")
[[ ${#STEPS[@]} -gt 0 ]] || STEPS=(repo code envs data weights check)
ENVS_DIR="$GEOTENET_ROOT/setup/envs"
CONDA_BIN="$(command -v mamba || command -v conda || true)"
SRC="$EARTH_MODELS_DIR/src" WEIGHTS="$EARTH_MODELS_DIR/weights"
EARTH_PY="$(env_python "$GEOTENET_ENV_EARTH")"
log() { printf '[earth setup] %s\n' "$*"; }

EARTH_AGENT_URL=https://github.com/opendatalab/Earth-Agent
EARTH_AGENT_COMMIT=ca1dfaef750654331308a434966d307f1728fd90
#      folder                                 url                                                               commit
CODE=("RemoteSAM                              https://github.com/1e12Leon/RemoteSAM                                ebb7bc278c7343c29c8c16b035289f78f40f0f72"
      "SM3Det                                 https://github.com/zcablii/SM3Det                                    1926f60fc3d4b4a343512822a11cbc2daf960eac"
      "e2cnn                                  https://github.com/QUVA-Lab/e2cnn                                    022d6ca4a78ab666f3c149d1849e324ed1d40238"
      "InstructSAM                            https://github.com/VoyagerXvoyagerx/InstructSAM                      4804fe34bbad895511e297d472a2f69cd33dd94d"
      "Remote-Sensing-Images-Classification   https://github.com/TangXu-Group/Remote-Sensing-Images-Classification  d4c5aa895b8c45164534bbd393911061683b1ff4")
# sha256 of the files the services read (relative to $EARTH_MODELS_DIR, or absolute)
declare -A SHA256=(
  [weights/RemoteSAMv1.pth]=f85dfa044a527f096b9e41eacfe298040d52e77fca642f46dfe1226745e137e7
  [weights/directsam_entityseg/model.safetensors]=b545e648b66fc54e9e60a461b60fc80f3553ae6111e6d2cc2e3ae29bfda36e0f
  [weights/directsam_entityseg/config.json]=da7e91f473b8372a1a448c9e9d2b9c41ab4c34f72ce1ddd1cfcb634b6eb0451f
  [weights/directsam_entityseg/preprocessor_config.json]=697d92c83640ee381065f575ebdaef42d00d44483a827b92265026c0173dcbbf
  [weights/remoteclip/RemoteCLIP-ViT-B-32.pt]=60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4
  [weights/SM3Det_convnext_b/iter_33468.pth]=1f7ae654ffbfa5758cc819fe6641367b7f7de04157ffc8b0c415ff5599b8c9e9
  [weights/SM3Det_convnext_b/SM3Det_convnext_b.py]=968659107899012dfa750f39f2277050f6e5086ddc4aa0fae6b05b423a2077ed
  [weights/mscn/AID_0_97.14.pth]=3aa7c67a58c704f1abc766d26dfd6d3f442a12acd8a45d0acc084ead932b7618
  [torch_home/hub/checkpoints/changeos_r101.pt]=5e8c3dd967c03cb63f9f1c327a90532126e8e9433d6c792c93661f33e440a2c5
  ["$EARTH_SAM2_CHECKPOINT"]=2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
  ["$EARTH_AGENT_DIR/benchmark/question.json"]=c9cc3269aab7666c6cd44b8af81c580c562c695a94251868c029f8c107989bc2
  ["$EARTH_AGENT_DIR/benchmark/model_results.csv"]=85ac479c4b857d2143d4def2ea375f5dc86a2b79c2d2d61d098e80d1ece7fb85
  ["$EARTH_AGENT_DIR/extracted_tool_calls_GT.json"]=39a39277b53978282241125c50cd92037684335c313485192ffe815bfcfe10a6
  ["$GEOTENET_ROOT/benchmarks/earth_bench/data/records.json"]=5d9d672e8f38a029b795f660203175abcb030bb0819dbdde9ac0df40c30acf91
)

clone_at() {   # clone_at <dir> <url> <commit>
    if [[ ! -d "$1/.git" ]]; then
        git clone --quiet "$2" "$1"
    fi
    git -C "$1" fetch --quiet origin "$3" 2>/dev/null || true
    git -C "$1" -c advice.detachedHead=false checkout --quiet "$3"
}

step_repo() {
    log "Earth-Agent @ ${EARTH_AGENT_COMMIT:0:7} -> $EARTH_AGENT_DIR"
    mkdir -p "$(dirname "$EARTH_AGENT_DIR")"
    clone_at "$EARTH_AGENT_DIR" "$EARTH_AGENT_URL" "$EARTH_AGENT_COMMIT"
    if [[ -f "$EARTH_AGENT_DIR/agent/tools/Perception_live.py" ]]; then
        log "patch already applied"
    else
        git -C "$EARTH_AGENT_DIR" apply --whitespace=nowarn "$HERE/patches/earth_agent_ca1dfae.patch"
    fi
}

step_data() {
    log "Earth-Bench data @ 49ce6b78 -> $EARTH_DATA_DIR"
    # online: lib.sh exports HF_HUB_OFFLINE=1, with which snapshot_download cannot fetch (download_data.py would retry
    # 60 x 330 s) and an existing folder is returned unchecked
    HF_HUB_OFFLINE=0 "$EARTH_PY" "$HERE/download_data.py" "$EARTH_DATA_DIR"
    local link="$EARTH_AGENT_DIR/benchmark/data"
    if [[ -L "$link" || ! -e "$link" ]]; then
        ln -sfn "$EARTH_DATA_DIR" "$link"
    else
        log "$link exists and is not a link: left as it is"
    fi
    mkdir -p "$EARTH_BENCH_DIR/map_cache_empty"
    "$EARTH_PY" -I "$HERE/build_records.py" --repo "$EARTH_AGENT_DIR" --check "$HERE/data/records.json"
}

conda_layer() {   # conda_layer <env name> <spec key>
    local prefix specs listfile
    prefix="$(env_prefix "$1")"
    [[ -n "$CONDA_BIN" ]] || { echo "conda / mamba not found" >&2; exit 1; }
    if [[ -d "$prefix/conda-meta" ]]; then log "$1: conda layer already present"; return 0; fi
    specs="$(awk '/^dependencies:/{d=1; next} d && /^  - /{sub(/^  - /, ""); print; next} d && /^[^ #]/{d=0}' "$ENVS_DIR/$2/environment.yml")"
    listfile="$(mktemp)"
    printf '%s\n' "$specs" > "$listfile"
    "$CONDA_BIN" create -y -p "$prefix" --override-channels -c conda-forge --file "$listfile"
    rm -f "$listfile"
}

pip_in() {   # pip_in <env name> <pip arguments...>
    local py
    py="$(env_python "$1")"; shift
    env -u PYTHONPATH PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=false PIP_DISABLE_PIP_VERSION_CHECK=1 "$py" -m pip "$@" \
        ${GEOTENET_PIP_ARGS:+$GEOTENET_PIP_ARGS}
}

step_envs() {
    local name key
    for key in earth earth-remotesam earth-instructsam earth-sm3det; do
        case "$key" in
            earth) name="$GEOTENET_ENV_EARTH" ;;
            earth-remotesam) name="$GEOTENET_ENV_EARTH_REMOTESAM" ;;
            earth-instructsam) name="$GEOTENET_ENV_EARTH_INSTRUCTSAM" ;;
            earth-sm3det) name="$GEOTENET_ENV_EARTH_SM3DET" ;;
        esac
        if [[ -f "$(env_prefix "$name")/.geotenet-setup-complete" ]]; then log "$name: complete"; continue; fi
        log "$name: creating from setup/envs/$key/{environment.yml,requirements.txt}"
        conda_layer "$name" "$key"
        pip_in "$name" install --no-deps -r "$ENVS_DIR/$key/requirements.txt"
        case "$key" in
            earth-instructsam)
                [[ -d "$SRC/InstructSAM" ]] || step_code
                pip_in "$name" install --no-deps -e "$SRC/InstructSAM" ;;
            earth-sm3det)
                [[ -d "$SRC/SM3Det" ]] || step_code
                # mmcv-full 1.7.0 from SM3Det's copy, CPU ops (the SM3Det service runs on CPU)
                ( export CUDA_VISIBLE_DEVICES= MMCV_WITH_OPS=1 FORCE_CUDA=0
                  pip_in "$name" install --no-deps --no-build-isolation "$SRC/SM3Det/mmcv" )
                # mmrotate (SM3Det) editable with build isolation: the env's setuptools 59.5.0 (needed above for mmcv's
                # pkg_resources) has no PEP 660 build_editable hook, which pip 26 requires for -e; setup.py imports no torch
                pip_in "$name" install --no-deps -e "$SRC/SM3Det"
                pip_in "$name" install --no-deps -e "$SRC/e2cnn" ;;
        esac
        touch "$(env_prefix "$name")/.geotenet-setup-complete"
    done
    # SAM 2.1 + ChangeOS: a venv over geotenet-tools (the 'specialists' environment)
    name="$GEOTENET_ENV_EARTH_SPECIALISTS"
    if [[ ! -f "$(env_prefix "$name")/.geotenet-setup-complete" ]]; then
        local base site
        base="$(env_python "$GEOTENET_ENV_TOOLS")"
        [[ -x "$base" ]] || { echo "create $GEOTENET_ENV_TOOLS first (setup/setup_envs.sh --only tools)" >&2; exit 1; }
        log "$name: venv over $GEOTENET_ENV_TOOLS"
        env -u PYTHONPATH "$base" -m venv --system-site-packages "$(env_prefix "$name")"
        pip_in "$name" install --no-deps -r "$ENVS_DIR/earth-specialists/requirements.txt"
        # SAM 2 from third_party/sam2 (the services run with python -I, so through a .pth file, not PYTHONPATH)
        site="$(env -u PYTHONPATH "$(env_python "$name")" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
        printf '%s\n' "$GEOTENET_ROOT/third_party" > "$site/geotenet-earth-third-party.pth"
        touch "$(env_prefix "$name")/.geotenet-setup-complete"
    fi
}

step_code() {
    local row folder url commit
    mkdir -p "$SRC"
    for row in "${CODE[@]}"; do
        read -r folder url commit <<<"$row"
        log "$folder @ ${commit:0:7}"
        clone_at "$SRC/$folder" "$url" "$commit"
    done
}

hf_get() {   # hf_get <repo> <revision> <target dir> [file ...]   (whole snapshot without files)
    local repo="$1" rev="$2" target="$3"; shift 3
    env -u PYTHONPATH HF_HUB_OFFLINE=0 "$EARTH_PY" -I - "$repo" "$rev" "$target" "$@" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
repo, rev, target, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
if files:
    for name in files:
        print(hf_hub_download(repo, name, revision=rev, local_dir=target))
else:
    print(snapshot_download(repo, revision=rev, local_dir=target))
PY
}

step_weights() {
    mkdir -p "$WEIGHTS/remoteclip" "$WEIGHTS/directsam_entityseg" "$WEIGHTS/SM3Det_convnext_b" "$WEIGHTS/mscn" \
             "$EARTH_MODELS_DIR/torch_home/hub/checkpoints"
    # SAM 2.1 hiera-large (shared with the release's SegmentObjectPixels) and bert-base-uncased (RemoteSAM's text encoder)
    [[ -f "$EARTH_SAM2_CHECKPOINT" ]] || bash "$GEOTENET_ROOT/setup/download_models.sh" --only sam2
    bash "$GEOTENET_ROOT/setup/download_models.sh" --only bert
    [[ -f "$WEIGHTS/remoteclip/RemoteCLIP-ViT-B-32.pt" ]] || \
        hf_get chendelong/RemoteCLIP bf1d8a3ccf2ddbf7c875705e46373bfe542bce38 "$WEIGHTS/remoteclip" RemoteCLIP-ViT-B-32.pt
    [[ -f "$WEIGHTS/directsam_entityseg/model.safetensors" ]] || \
        hf_get chendelong/DirectSAM-EntitySeg-1024px-0501 f91eb94316e2a59714397df791e53e54fee0a41e "$WEIGHTS/directsam_entityseg"
    # RemoteSAM v1 (the authors' Hugging Face model repository; checked by sha256 below)
    [[ -f "$WEIGHTS/RemoteSAMv1.pth" ]] || hf_get 1e12Leon/RemoteSAM a6d09f44bac5b64be7f74980b15afb2a749b5e92 "$WEIGHTS" RemoteSAMv1.pth
    # ChangeOS r101 TorchScript (official GitHub release v0.2), where the changeos package looks for it (TORCH_HOME)
    [[ -f "$EARTH_MODELS_DIR/torch_home/hub/checkpoints/changeos_r101.pt" ]] || \
        curl -fL https://github.com/Z-Zheng/ChangeOS/releases/download/v0.2/changeos_r101.pt \
             -o "$EARTH_MODELS_DIR/torch_home/hub/checkpoints/changeos_r101.pt"
    [[ -f "$WEIGHTS/SM3Det_convnext_b/iter_33468.pth" && -f "$WEIGHTS/SM3Det_convnext_b/SM3Det_convnext_b.py" ]] || \
        log "MANUAL: SM3Det ConvNeXt-B from Kaggle (greatbird/sm3det: ckpt/SM3Det_convnext_b/{SM3Det_convnext_b.py,iter_33468.pth}) -> $WEIGHTS/SM3Det_convnext_b/"
    [[ -f "$WEIGHTS/mscn/AID_0_97.14.pth" ]] || \
        log "MANUAL: MSCN AID_0_97.14.pth (Baidu Pan link in Earth-Agent online_infer tools/models/README.MD, code 1234) -> $WEIGHTS/mscn/"
}

step_check() {
    local rel file status=0
    for rel in "${!SHA256[@]}"; do
        file="$rel"; [[ "$rel" == /* ]] || file="$EARTH_MODELS_DIR/$rel"
        if [[ ! -f "$file" ]]; then
            echo "MISSING   $file"; status=1
        elif [[ "$(sha256sum "$file" | cut -d' ' -f1)" == "${SHA256[$rel]}" ]]; then
            echo "ok        $file"
        else
            echo "MISMATCH  $file"; status=1
        fi
    done
    local row folder commit
    for row in "${CODE[@]}"; do
        read -r folder _ commit <<<"$row"
        [[ "$(git -C "$SRC/$folder" rev-parse HEAD 2>/dev/null)" == "$commit" ]] && echo "ok        $SRC/$folder @ ${commit:0:7}" \
            || { echo "WRONG     $SRC/$folder (want $commit)"; status=1; }
    done
    [[ "$(git -C "$EARTH_AGENT_DIR" rev-parse HEAD 2>/dev/null)" == "$EARTH_AGENT_COMMIT" ]] \
        && echo "ok        $EARTH_AGENT_DIR @ ${EARTH_AGENT_COMMIT:0:7}" || { echo "WRONG     $EARTH_AGENT_DIR"; status=1; }
    local dump
    dump="$(mktemp -d)"
    if (cd "$dump" && env -u PYTHONPATH -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA "$EARTH_PY" "$HERE/bridge/earth_bridge.py" \
            --repo "$EARTH_AGENT_DIR" --out "$dump/out" --dump "$dump/tools.json" >/dev/null 2>&1) \
       && [[ "$("$EARTH_PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$dump/tools.json")" == 104 ]]; then
        echo "ok        bridge lists Earth-Agent's 104 tools"
    else
        echo "FAIL      bridge tool listing"; status=1
    fi
    rm -rf "$dump"
    return "$status"
}

for step in "${STEPS[@]}"; do
    case "$step" in
        repo|code|envs|data|weights|check) "step_$step" ;;
        *) echo "unknown step $step (repo code envs data weights check)" >&2; exit 2 ;;
    esac
done
