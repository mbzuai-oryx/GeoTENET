#!/bin/bash
# Run one shard: start the servers, run GeoTENET on the shard's records (resuming from its checkpoint), stop the servers.
#   scripts/run_eval.sh --out DIR [--shard I/N] [--limit K] [--mode eval|check-tools] [--tools NAME,...]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/lib.sh"
OUT="" SHARD="0/1" LIMIT="" MODE="eval" TOOLS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --shard) SHARD="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --tools) TOOLS="$2"; shift 2 ;;
        -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
: "${OUT:?--out is required}"
: "${GEOTENET_BENCHMARK:?run through geotenet, or export the output of: geotenet env --benchmark NAME}"
geotenet_init
INDEX="${SHARD%/*}" COUNT="${SHARD#*/}"
FOLDER="$(mkdir -p "$OUT/shard$INDEX" && cd "$OUT/shard$INDEX" && pwd)"
RUN_DIR="$FOLDER/run"
CKPT="$FOLDER/ckpt.jsonl"
mkdir -p "$RUN_DIR/logs" "$GEOTENET_MAP_CACHE"
# A state file left by a run that was killed hard: its processes are gone (or must be stopped by hand).
[[ -f "$RUN_DIR/services.env" ]] && mv "$RUN_DIR/services.env" "$RUN_DIR/services.env.stale.$(date +%s)"
for path in "$GEOTENET_IMAGES" $([[ "$MODE" == eval ]] && echo "$GEOTENET_RECORDS"); do
    [[ -e "$path" ]] || { echo "Missing $path (run: geotenet setup --benchmark $GEOTENET_BENCHMARK)" >&2; exit 1; }
done

PY_AGENT="$(env_python "$GEOTENET_ENV_AGENT")"
if [[ "$MODE" == eval ]]; then
    N="$("$PY_AGENT" - "$GEOTENET_RECORDS" "$INDEX" "$COUNT" "$FOLDER/dataset.json" "$LIMIT" <<'PY'
import json, sys
records, index, count, target, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
rows = json.load(open(records))[index::count]
if limit:
    rows = rows[: int(limit)]
text = json.dumps(rows, ensure_ascii=False)
try:
    same = open(target).read() == text
except FileNotFoundError:
    same = None
if same is False:
    raise SystemExit(f"{target} differs from shard {index}/{count} of {records}: use a new output folder")
if same is None:
    open(target, "w").write(text)
print(len(rows))
PY
)"
    DONE=0
    [[ -f "$CKPT" ]] && DONE="$(grep -c . "$CKPT" || true)"
    echo "=== $GEOTENET_BENCHMARK shard $INDEX/$COUNT: $N records, $DONE saved ($FOLDER)"
    if (( DONE >= N )); then
        echo "Shard complete; nothing to run."
        exit 0
    fi
fi

# ---- ChangeDetection building tables of this shard's image pairs (tools.change_detection: live) -------------------
# Built before the servers start (they need the GPU); pairs that have a table in $OUT/cd_tables are not built again.
if [[ "$MODE" == eval && "${GEOTENET_CD_MODE:-cache}" == live && "$GEOTENET_BENCHMARK" == openearthagent ]]; then
    PY_CDBUILD="$(env_python "$GEOTENET_ENV_CDBUILD")"
    [[ -x "$PY_CDBUILD" ]] || { echo "tools.change_detection is live, but the environment $GEOTENET_ENV_CDBUILD is" \
        "missing ($PY_CDBUILD); with live in the configuration, run: geotenet setup --only envs" >&2; exit 1; }
    CD_TABLES_DIR="$(cd "$OUT" && pwd)/cd_tables"
    echo "=== ChangeDetection building tables (live) -> $CD_TABLES_DIR"
    env -u PYTHONPATH PYTHONNOUSERSITE=1 "$PY_CDBUILD" -B "$GEOTENET_ROOT/geotenet/tools/cd_tables/build.py" \
        --records "$FOLDER/dataset.json" --images "$GEOTENET_IMAGES" --out "$CD_TABLES_DIR" \
        --work "$FOLDER/cd_tables_work" --log "$FOLDER/cd_tables_build.log"
    export GEOTENET_CD_TABLES="$CD_TABLES_DIR/index.json"
fi

BRIDGE_PIDS="" PERCEPTION_STATE=""
if [[ -n "${GEOTENET_BRIDGE:-}" ]]; then
    # shellcheck disable=SC1090
    source "$GEOTENET_BRIDGE"
fi
cleanup() {
    local status=$?
    bash "$HERE/stop_all.sh" --run-dir "$RUN_DIR" || true
    if [[ -n "${GEOTENET_BRIDGE:-}" ]]; then bridge_stop || true; fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# ---- a benchmark's own tools (DORA, Earth-Bench) -----------------------------------------------------------------
if [[ -n "${GEOTENET_BRIDGE:-}" ]]; then
    bridge_start "$FOLDER"
fi

# ---- OpenStreetMap endpoints for AddPoisLayer: a local frozen Overpass server (if configured) first ----------------
ENDPOINTS="$OVERPASS_PUBLIC_ENDPOINTS"
if [[ -n "${OVERPASS_DB_DIR:-}" ]]; then
    export OVERPASS_CLIENT_PID=$$
    overpass_url="$(OVERPASS_PYTHON="$PY_AGENT" bash "$HERE/overpass/overpass_local.sh" start)"
    # Restart it (shared with other runs on this machine) if it stops answering.
    ( set +e
      while sleep 5; do
          code="$(curl -s -m 20 -o /dev/null -w '%{http_code}' --data-urlencode 'data=[out:json][timeout:15];node(0,0,0.0001,0.0001);out;' "$overpass_url/interpreter")"
          if [[ "$code" != 200 ]]; then
              echo "$(date -Is) local Overpass not answering (HTTP $code); restarting it" >&2
              OVERPASS_PYTHON="$PY_AGENT" bash "$HERE/overpass/overpass_local.sh" start >/dev/null
          fi
      done ) &
    save_state "$RUN_DIR" "OVERPASS_WATCHDOG_PID=$!" "OVERPASS_CLIENT_PID=$$" "OVERPASS_DB_DIR=$OVERPASS_DB_DIR" \
               "OVERPASS_EXEC_DIR=$OVERPASS_EXEC_DIR"
    ENDPOINTS="$overpass_url,$ENDPOINTS"
elif [[ -n "${OVERPASS_URL:-}" ]]; then
    ENDPOINTS="$OVERPASS_URL,$ENDPOINTS"
fi
export OVERPASS_ENDPOINTS="$ENDPOINTS"

# ---- servers ------------------------------------------------------------------------------------------------------
bash "$HERE/start_vllm.sh" --run-dir "$RUN_DIR"
bash "$HERE/start_tools.sh" --run-dir "$RUN_DIR"
run_state "$RUN_DIR"

# ---- agent -----------------------------------------------------------------------------------------------------------
activate_env "$GEOTENET_ENV_AGENT"
mkdir -p "$RUN_DIR/artifacts"
if [[ "$MODE" == check-tools ]]; then
    python "$GEOTENET_ROOT/scripts/check_tools.py" --run-dir "$RUN_DIR" ${TOOLS:+--tools "$TOOLS"} \
        2>&1 | tee -a "$FOLDER/check_tools.log"
    exit "${PIPESTATUS[0]}"
fi
set +e
python -m geotenet.agent.run \
    --records "$FOLDER/dataset.json" \
    --checkpoint "$CKPT" \
    --controller "$CONTROLLER_ADDR" \
    --base-url "http://127.0.0.1:$QWEN_PORT/v1" \
    --image-dir "$GEOTENET_IMAGES" \
    --cache-dir "$GEOTENET_MAP_CACHE" \
    --save-dir "$RUN_DIR/artifacts" \
    --reviewer-log "$FOLDER/reviewer.jsonl" \
    --request-log "$RUN_DIR/requests.jsonl" 2>&1 | tee -a "$FOLDER/execution.log"
status=${PIPESTATUS[0]}
set -e
DONE="$(grep -c . "$CKPT" 2>/dev/null || true)"
echo "shard $INDEX/$COUNT exited $status; ${DONE:-0}/$N records saved"
exit "$status"
