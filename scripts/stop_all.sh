#!/bin/bash
# Stop the servers recorded in <run dir>/services.env (tool server, vLLM servers, a local Overpass server).
#   scripts/stop_all.sh --run-dir DIR
set -uo pipefail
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
[[ -f "$RUN_DIR/services.env" ]] || { echo "nothing recorded in $RUN_DIR/services.env"; exit 0; }
run_state "$RUN_DIR"
for pid in ${TOOLS_PID:-} ${QWEN_PID:-} ${RSCOVLM_PID:-}; do
    echo "stopping process group $pid"
    stop_group "$pid"
done
if [[ -n "${OVERPASS_WATCHDOG_PID:-}" ]]; then
    kill "$OVERPASS_WATCHDOG_PID" 2>/dev/null || true
fi
if [[ -n "${OVERPASS_CLIENT_PID:-}" && -n "${OVERPASS_DB_DIR:-}" ]]; then
    OVERPASS_CLIENT_PID="$OVERPASS_CLIENT_PID" bash "$(dirname "${BASH_SOURCE[0]}")/overpass/overpass_local.sh" stop || true
fi
mv "$RUN_DIR/services.env" "$RUN_DIR/services.env.stopped.$(date +%s)"
