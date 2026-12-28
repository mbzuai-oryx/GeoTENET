# Earth-Bench's tools (sourced by scripts/run_eval.sh): the live perception services and Earth-Agent's tool servers.

bridge_start() {   # bridge_start <shard folder>
    local folder="$1" port earth_py
    earth_py="$(env_python "$GEOTENET_ENV_EARTH")"
    for path in "$EARTH_AGENT_DIR/agent/tools/Perception_live.py" "$EARTH_AGENT_DIR/benchmark/data" \
                "$EARTH_AGENT_DIR/benchmark/question.json"; do
        [[ -e "$path" ]] || { echo "Missing $path (run: geotenet setup --benchmark earth_bench)" >&2; return 1; }
    done
    PERCEPTION_STATE="$folder/perception"
    bash "$GEOTENET_ROOT/benchmarks/earth_bench/perception/start.sh" start --state "$PERCEPTION_STATE" || return 1
    mkdir -p "$folder/run/earth" "$folder/earth_out"
    port="$(free_port "$earth_py")"
    env -u PYTHONPATH -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA setsid "$earth_py" \
        "$GEOTENET_ROOT/benchmarks/earth_bench/bridge/earth_bridge.py" --repo "$EARTH_AGENT_DIR" --out "$folder/earth_out" \
        --port "$port" >> "$folder/run/earth/bridge.log" 2>&1 &
    BRIDGE_PIDS="$!"
    wait_http "http://127.0.0.1:$port/health" 600 "$BRIDGE_PIDS" \
        || { echo "the Earth-Bench bridge did not start; see $folder/run/earth/bridge.log" >&2; return 1; }
    echo "Earth-Bench bridge on 127.0.0.1:$port ($(curl -sf "http://127.0.0.1:$port/health"))"
    export GEOTENET_TOOL_BRIDGE="http://127.0.0.1:$port"
}

bridge_stop() {
    local pid
    for pid in ${BRIDGE_PIDS:-}; do
        stop_group "$pid"
    done
    BRIDGE_PIDS=""
    if [[ -n "${PERCEPTION_STATE:-}" ]]; then
        bash "$GEOTENET_ROOT/benchmarks/earth_bench/perception/start.sh" stop --state "$PERCEPTION_STATE" || true
        PERCEPTION_STATE=""
    fi
}
