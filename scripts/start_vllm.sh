#!/bin/bash
# Start the vLLM servers of a run (Qwen3.8-27B with the planner, executor and router LoRAs; RSCoVLM-7B for OpenEarthAgent).
#   scripts/start_vllm.sh --run-dir DIR
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
RUN_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
: "${RUN_DIR:?--run-dir is required}"
geotenet_init
mkdir -p "$RUN_DIR/logs"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
if [[ -f "$RUN_DIR/services.env" ]] && grep -q "QWEN_PID=" "$RUN_DIR/services.env"; then
    echo "$RUN_DIR/services.env already records servers; run scripts/stop_all.sh --run-dir $RUN_DIR first" >&2
    exit 1
fi
export TMPDIR="${TMPDIR:-/tmp}/geotenet_${SLURM_JOB_ID}"
export TMP="$TMPDIR" TEMP="$TMPDIR" VLLM_RPC_BASE_PATH="$TMPDIR" XDG_CACHE_HOME="$GEOTENET_CACHE_DIR/xdg/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
save_state "$RUN_DIR" "SLURM_JOB_ID=$SLURM_JOB_ID" "TMPDIR=$TMPDIR" "XDG_CACHE_HOME=$XDG_CACHE_HOME"

RSCOVLM="${GEOTENET_RSCOVLM:-on}"
REQUIRED_FILES=("$QWEN_BASE_MODEL/config.json" "$GEOTENET_ADAPTERS/planner/adapter_model.safetensors"
                "$GEOTENET_ADAPTERS/executor/adapter_model.safetensors" "$GEOTENET_ROUTER_ADAPTER/adapter_model.safetensors")
[[ "$RSCOVLM" == off ]] || REQUIRED_FILES+=("$MODELS_DIR/RSCoVLM-7B-2512/config.json")
for path in "${REQUIRED_FILES[@]}"; do
    [[ -e "$path" ]] || { echo "Missing $path (run: geotenet setup --only models)" >&2; exit 1; }
done

# ---- 1. RSCoVLM (the router's sixth detector) -----------------------------------------------------------------
if [[ "$RSCOVLM" == off ]]; then
    echo "RSCoVLM not started (not used by the $GEOTENET_BENCHMARK tools)"
else
RSCOVLM_PORT="$(free_port "$(env_python "$GEOTENET_ENV_VLLM")")"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" setsid "$(env_python "$GEOTENET_ENV_VLLM")" \
    -m vllm.entrypoints.openai.api_server --model "$MODELS_DIR/RSCoVLM-7B-2512" \
    --served-model-name rscovlm --host 127.0.0.1 --port "$RSCOVLM_PORT" --dtype bfloat16 --max-model-len 8192 \
    --gpu-memory-utilization 0.14 --limit-mm-per-prompt '{"image":1,"video":0}' \
    --mm-processor-kwargs '{"min_pixels":50176,"max_pixels":1016064}' --allowed-local-media-path / --seed 0 \
    --no-enable-prefix-caching > "$RUN_DIR/logs/rscovlm.log" 2>&1 &
RSCOVLM_PID=$!
save_state "$RUN_DIR" "RSCOVLM_PID=$RSCOVLM_PID" "RSCOVLM_ENDPOINT=http://127.0.0.1:$RSCOVLM_PORT/v1"
wait_http "http://127.0.0.1:$RSCOVLM_PORT/health" 600 "$RSCOVLM_PID" || { echo "RSCoVLM did not start; see $RUN_DIR/logs/rscovlm.log" >&2; exit 1; }
echo "RSCoVLM ready at http://127.0.0.1:$RSCOVLM_PORT/v1"
fi

# ---- 2. Qwen3.8-27B + LoRAs ------------------------------------------------------------------------------------
LORA_MODULES=(
    "planner=$GEOTENET_ADAPTERS/planner"
    "executor=$GEOTENET_ADAPTERS/executor"
    "router=$GEOTENET_ROUTER_ADAPTER"
)
REQUIRED="planner,executor,router"
(
    set +u
    eval "$(conda shell.bash hook)"
    conda activate "$(env_prefix "$GEOTENET_ENV_VLLM")"
    set -u
    # Determinism (vLLM 0.26 on Hopper): fixed cuBLAS workspace, cached Triton autotuning, LoRA shrink split_k=1
    # (configs/vllm_deterministic_lora, configured for an H200 NVL), --seed 0; dev mode exposes /is_sleeping for the checks.
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_CACHE_AUTOTUNING=1 TRITON_CACHE_DIR="$GEOTENET_CACHE_DIR/triton"
    export VLLM_TUNED_CONFIG_FOLDER="$GEOTENET_ROOT/configs/vllm_deterministic_lora" VLLM_SERVER_DEV_MODE=1
    exec setsid vllm serve "$QWEN_BASE_MODEL" \
        --cpu-offload-gb 0 \
        --limit-mm-per-prompt '{"image":{"count":7,"width":1536,"height":1536},"video":0}' \
        --host 127.0.0.1 --port "$QWEN_PORT" \
        --served-model-name "$QWEN_BASE_MODEL" \
        --max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.53 \
        --dtype auto --tensor-parallel-size 1 --kv-cache-dtype auto --seed 0 \
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
        --enable-lora --max-lora-rank 32 --max-loras 3 --max-cpu-loras 3 \
        --lora-modules "${LORA_MODULES[@]}"
) > "$RUN_DIR/logs/qwen_vllm.log" 2>&1 &
QWEN_PID=$!
save_state "$RUN_DIR" "QWEN_PID=$QWEN_PID" "QWEN_PORT=$QWEN_PORT" "VLM_EXECUTOR_BASE_URL=http://127.0.0.1:$QWEN_PORT/v1" \
           "QWEN_API_PORT_OVERRIDE=$QWEN_PORT"
"$(env_python "$GEOTENET_ENV_VLLM")" - "$QWEN_PID" "$QWEN_PORT" "$REQUIRED" 1800 <<'PY'
import json, os, sys, time, urllib.request
pid, port, required, timeout = int(sys.argv[1]), sys.argv[2], set(sys.argv[3].split(",")), int(sys.argv[4])
url, deadline = f"http://127.0.0.1:{port}/v1/models", time.time() + timeout
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit("Qwen vLLM exited before becoming ready")
    try:
        names = {m["id"] for m in json.loads(urllib.request.urlopen(url, timeout=5).read())["data"]}
        if required <= names:
            break
    except Exception:
        pass
    time.sleep(5)
else:
    sys.exit(f"Timed out after {timeout}s waiting for {url}")
for model in sorted(required, key=["planner", "executor", "router"].index):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                       "max_tokens": 16, "temperature": 0.0}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
    if not json.loads(urllib.request.urlopen(request, timeout=300).read()).get("choices"):
        sys.exit(f"LoRA smoke request returned no choices for {model}")
    print(f"LoRA inference smoke passed for {model}.", flush=True)
PY
# vllm serve runs as a child of the exec'd subshell: the server process is the one whose command line holds the model.
SERVER_PID="$(pgrep -g "$QWEN_PID" -f "vllm serve $QWEN_BASE_MODEL" | head -n 1)"
SERVER_PID="${SERVER_PID:-$QWEN_PID}"
# Ownership contract of the resident server (server_lease.py): the tool workers check it on every call.
CONTRACT="$RUN_DIR/server_contract_${SLURM_JOB_ID}.json"
rm -f "$CONTRACT"
PYTHONPATH="$GEOTENET_ROOT" "$(env_python "$GEOTENET_ENV_VLLM")" \
    "$GEOTENET_ROOT/geotenet/tools/detection/server_lease.py" \
    --base-url "http://127.0.0.1:$QWEN_PORT/v1" --pid "$SERVER_PID" --base-model "$QWEN_BASE_MODEL" \
    --output "$CONTRACT" --extra-model router
save_state "$RUN_DIR" "RESIDENT_SERVER_CONTRACT=$CONTRACT"
echo "Qwen3.8-27B ready at http://127.0.0.1:$QWEN_PORT/v1 (pid $SERVER_PID)"
