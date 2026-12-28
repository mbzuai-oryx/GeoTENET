#!/bin/bash
# Start the tool server (controller + the benchmark's workers) and wait until every worker is registered.
#   scripts/start_tools.sh --run-dir DIR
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
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
run_state "$RUN_DIR"
: "${RESIDENT_SERVER_CONTRACT:?start scripts/start_vllm.sh --run-dir $RUN_DIR first}"
export RUN_DIR
export IMAGE_DIR="${GEOTENET_IMAGES:?run through geotenet (GEOTENET_IMAGES)}"
export CD_TABLES_INDEX="${GEOTENET_CD_TABLES:-none}"
export EVAL_WORKER_LOG_DIR="$RUN_DIR/workers/${SLURM_JOB_ID}"
mkdir -p "$EVAL_WORKER_LOG_DIR" "$RUN_DIR/worker_cwd" "$RUN_DIR/worker_logs" "$RUN_DIR/artifacts" \
         "$RUN_DIR/tool_artifacts" "$RUN_DIR/detector_tmp" "$RUN_DIR/ocr" "$RUN_DIR/config"
# PROJ data of the tool-server env's rasterio, for DisplayOnMap (and the offline GeoTIFF tools in the agent process).
export GEOTENET_PROJ_LIB="$("$(env_python "$GEOTENET_ENV_TOOLS")" -c 'import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec("rasterio").origin), "proj_data"))')"
export NLTK_DATA
# AddPoisLayer tries these Overpass endpoints in order (scripts/run_eval.sh puts a local server first).
if [[ -z "${OVERPASS_ENDPOINTS:-}" ]]; then
    export OVERPASS_ENDPOINTS="${OVERPASS_URL:+$OVERPASS_URL,}$OVERPASS_PUBLIC_ENDPOINTS"
fi

PY_TOOLS="$(env_python "$GEOTENET_ENV_TOOLS")"
"$PY_TOOLS" "$GEOTENET_ROOT/scripts/render_config.py" "$GEOTENET_SERVICES" "$RUN_DIR/config/services.yaml"
"$PY_TOOLS" "$GEOTENET_ROOT/scripts/render_config.py" "$GEOTENET_ROOT/configs/detection/vlm_routing.json" "$RUN_DIR/config/vlm_routing.json"
"$PY_TOOLS" "$GEOTENET_ROOT/scripts/render_config.py" "$GEOTENET_ROOT/configs/detection/ocr.json" "$RUN_DIR/config/ocr.json"

activate_env "$GEOTENET_ENV_TOOLS"
OFFSET=$((GEOTENET_PORT_BASE - 20001))
export TOOL_CONTROLLER_PORT="$GEOTENET_PORT_BASE"
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" setsid python \
    "$GEOTENET_ROOT/geotenet/tools/scripts/launch_scripts/start_server_local.py" \
    --config "$RUN_DIR/config/services.yaml" --port-offset "$OFFSET" \
    --worker-cuda-visible-devices "$CUDA_VISIBLE_DEVICES" \
    --controller-addr-location "$RUN_DIR/controller_addr.json" \
    --log-folder "$EVAL_WORKER_LOG_DIR" > "$RUN_DIR/logs/tool_server.log" 2>&1 &
TOOLS_PID=$!
save_state "$RUN_DIR" "TOOLS_PID=$TOOLS_PID" "EVAL_WORKER_LOG_DIR=$EVAL_WORKER_LOG_DIR" "GEOTENET_PROJ_LIB=$GEOTENET_PROJ_LIB" \
           "CONTROLLER_ADDR=$CONTROLLER_ADDR"
echo "Waiting for tool workers to register..."
SERVER_PID="$TOOLS_PID" SERVICES_FILE="$RUN_DIR/config/services.yaml" python - <<'PY'
import json, os, socket, sys, time, urllib.parse, urllib.request
import yaml
server_pid, port = int(os.environ["SERVER_PID"]), int(os.environ["TOOL_CONTROLLER_PORT"])
# The workers of the rendered services file.
with open(os.environ["SERVICES_FILE"]) as handle:
    expected = {next(iter(item)) for item in yaml.safe_load(handle)["tool_worker_config"]}


def post(path, payload=b"{}"):
    request = urllib.request.Request(f"http://localhost:{port}/{path}", data=payload,
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=2) as response:
        return json.loads(response.read().decode("utf-8"))


def unreachable(models):
    bad = []
    for model in sorted(models):
        address = post("get_worker_address", json.dumps({"model": model}).encode()).get("address", "")
        parsed = urllib.parse.urlparse(address)
        try:
            socket.create_connection((parsed.hostname, parsed.port), timeout=2).close()
        except (OSError, TypeError):
            bad.append(model)
    return bad


stable, last = 0, sorted(expected)
for _ in range(180):
    try:
        os.kill(server_pid, 0)
    except OSError:
        sys.exit("Tool server process exited before all workers registered.")
    try:
        post("refresh_all_workers")
        missing = sorted(expected - set(post("list_models").get("models", [])))
        bad = unreachable(expected) if not missing else []
        if not missing and not bad:
            stable += 1
            if stable >= 3:
                print(f"All {len(expected)} tool workers remained registered for three checks.")
                sys.exit(0)
            time.sleep(2)
            continue
        stable, last = 0, missing or bad
        print(f"Waiting for workers: {last}", flush=True)
    except Exception as exc:
        print(f"Controller not ready yet: {exc}", flush=True)
    time.sleep(2)
sys.exit(f"Timed out waiting for tool workers. Still missing: {last}")
PY
