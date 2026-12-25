# DORA's tool bridge (sourced by scripts/run_eval.sh): DORA's six MCP tool servers behind one HTTP endpoint.

bridge_start() {   # bridge_start <shard folder>
    local folder="$1" port dora_py
    dora_py="$(env_python "$GEOTENET_ENV_DORA")"
    for path in "$dora_py" "$DORA_CODE/scripts/evaluate.py" "$DORA_DATA/tasks" "$DORA_DATA/checkpoints"; do
        [[ -e "$path" ]] || { echo "Missing $path (run: geotenet setup --benchmark dora)" >&2; return 1; }
    done
    mkdir -p "$folder/run/logs" "$folder/run/dora_tmp"
    port="$(free_port "$dora_py")"
    env -u PYTHONPATH -u PYTHONHOME -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA DORA_DATA="$DORA_DATA" \
        CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" setsid "$dora_py" "$GEOTENET_ROOT/benchmarks/dora/bridge/bridge.py" \
        --tmp "$folder/run/dora_tmp" --port "$port" --summarizer-upstream "http://127.0.0.1:$QWEN_PORT/v1" \
        --summarizer-effort medium --summarizer-log "$folder/run/summarizer.jsonl" \
        >> "$folder/run/logs/bridge.log" 2>&1 &
    BRIDGE_PIDS="$!"
    wait_http "http://127.0.0.1:$port/health" 600 "$BRIDGE_PIDS" \
        || { echo "the DORA bridge did not start; see $folder/run/logs/bridge.log" >&2; return 1; }
    echo "DORA bridge on 127.0.0.1:$port ($(curl -sf "http://127.0.0.1:$port/health"))"
    export GEOTENET_TOOL_BRIDGE="http://127.0.0.1:$port"
}

bridge_stop() {
    local pid
    for pid in ${BRIDGE_PIDS:-}; do
        stop_group "$pid"
    done
    BRIDGE_PIDS=""
}
