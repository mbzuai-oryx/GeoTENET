# shellcheck shell=bash
# Shared helpers of the launch scripts (sourced, not executed). `geotenet` exports the configuration; a script run by
# hand loads it here (configs/geotenet.yaml, through `python3 -m geotenet env`).

geotenet_init() {
    GEOTENET_ROOT="${GEOTENET_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
    export GEOTENET_ROOT
    if [[ "${GEOTENET_CONFIG_LOADED:-}" != 1 ]]; then
        local exports
        exports="$(PYTHONPATH="$GEOTENET_ROOT" python3 -m geotenet env ${GEOTENET_BENCHMARK:+--benchmark "$GEOTENET_BENCHMARK"})" \
            || { echo "cannot read the configuration (python3 with PyYAML is needed)" >&2; return 1; }
        eval "$exports"
    fi
    if [[ -z "${GEOTENET_CONDA_ENVS:-}" ]]; then
        GEOTENET_CONDA_ENVS="$(conda info --base)/envs"
    fi
    export GEOTENET_CONDA_ENVS
    export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    export GEOTENET_CACHE_DIR="$OUTPUT_DIR/cache"
    # Shared Triton / inductor / vLLM compile caches: launches reuse the same compiled kernels.
    export VLLM_CACHE_ROOT="$GEOTENET_CACHE_DIR/vllm" TORCHINDUCTOR_CACHE_DIR="$GEOTENET_CACHE_DIR/inductor"
    export CANDIDATE_CACHE_DIR="$OUTPUT_DIR/candidate_cache"
    mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$CANDIDATE_CACHE_DIR"
    # Ownership token of this run's servers (tools/detection/server_lease.py and the OCR backend require one;
    # it is the Slurm job id under Slurm). Every process of one run must see the same value.
    export SLURM_JOB_ID="${SLURM_JOB_ID:-local-$(date +%s)-$$}"
    export QWEN_PORT="$((GEOTENET_PORT_BASE + 26))"
    export CONTROLLER_ADDR="http://127.0.0.1:${GEOTENET_PORT_BASE}"
}

env_prefix() { echo "$GEOTENET_CONDA_ENVS/$1"; }
env_python() { echo "$GEOTENET_CONDA_ENVS/$1/bin/python"; }

activate_env() {   # activate_env <env name>: put the repository on PYTHONPATH, then activate the env
    # The repository must be on PYTHONPATH BEFORE the activation: QGIS's activate.d script (geotenet-tools,
    # geotenet-agent) saves the PYTHONPATH it finds and its deactivate.d script restores exactly that value, and the
    # workers started with `conda run -p <env>` deactivate the launcher's env first.
    # third_party/mmdetection_lae provides mmdet (ObjectDetection worker, LAE-DINO detector).
    export PYTHONPATH="$GEOTENET_ROOT:$GEOTENET_ROOT/third_party:$GEOTENET_ROOT/third_party/mmdetection_lae${PYTHONPATH:+:$PYTHONPATH}"
    set +u
    eval "$(conda shell.bash hook)"
    conda activate "$(env_prefix "$1")"
    set -u
}

run_state() {   # run_state <run dir>: load the services' state written by start_vllm.sh / start_tools.sh
    if [[ -f "$1/services.env" ]]; then
        set -a
        # shellcheck disable=SC1091
        source "$1/services.env"
        set +a
    fi
}

save_state() {   # save_state <run dir> NAME=value ...
    local dir="$1"; shift
    mkdir -p "$dir"
    local kv
    for kv in "$@"; do
        printf 'export %q\n' "$kv" >> "$dir/services.env"
    done
}

wait_http() {   # wait_http <url> <seconds> [pid]
    local url="$1" seconds="$2" pid="${3:-}" i
    for ((i = 0; i < seconds; i += 5)); do
        curl -sf -o /dev/null "$url" && return 0
        if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
            echo "process $pid exited before $url answered" >&2
            return 1
        fi
        sleep 5
    done
    echo "timed out after ${seconds}s waiting for $url" >&2
    return 1
}

stop_group() {   # stop_group <pid>: SIGINT, then TERM, then KILL the process group led by pid
    local pgid="$1" i
    kill -0 -- "-$pgid" 2>/dev/null || return 0
    kill -INT -- "-$pgid" 2>/dev/null || true
    for i in $(seq 1 45); do kill -0 -- "-$pgid" 2>/dev/null || return 0; sleep 1; done
    kill -TERM -- "-$pgid" 2>/dev/null || true
    sleep 10
    kill -KILL -- "-$pgid" 2>/dev/null || true
}

free_port() {   # free_port <python>: a port the OS reports free
    "$1" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'
}
