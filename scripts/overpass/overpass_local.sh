#!/bin/bash
# Local, frozen Overpass server for AddPoisLayer, shared by the evaluations on one machine (one daemon per installation).
#   overpass_local.sh start|stop|status   (start prints the endpoint URL; stop ends it when no evaluation uses it)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # overpass_http.py sits next to this script
EXEC_DIR="${OVERPASS_EXEC_DIR:?Set OVERPASS_EXEC_DIR to the Overpass installation (bin/dispatcher, cgi-bin/)}"
SHM_NAME="$(cat "$EXEC_DIR/shared_memory_name" 2>/dev/null || echo osm3s_osm_base)"
DB_DIR="${OVERPASS_DB_DIR:?Set OVERPASS_DB_DIR to the Overpass database folder}"
DB_DIR="${DB_DIR%/}"
PORT="${OVERPASS_PORT:-19870}"
RUN_DIR="${OVERPASS_RUN_DIR:-$(dirname "$DB_DIR")/overpass_run}"
CLIENT="${OVERPASS_CLIENT_PID:-$PPID}"
PYTHON="${OVERPASS_PYTHON:-python3}"
URL="http://127.0.0.1:$PORT/api"

if [[ "${1:-}" == start && ! -s "$DB_DIR/nodes.bin" ]]; then
    echo "No Overpass database in $DB_DIR" >&2
    exit 1
fi
mkdir -p "$RUN_DIR/clients"
exec 8>"$RUN_DIR/lock"
flock 8

DISPATCHER_BIN="$(readlink -f "$EXEC_DIR/bin/dispatcher")"
# The daemon is found by its executable (never by command-line text, which a shell could also contain).
dispatcher_pids() {
    local pid
    for pid in $(pgrep -u "$(id -u)" -x dispatcher); do
        [[ "$(readlink -f "/proc/$pid/exe" 2>/dev/null)" == "$DISPATCHER_BIN" ]] && echo "$pid"
    done
    return 0
}
dispatcher_alive() { [[ -n "$(dispatcher_pids)" ]]; }
# Those of them serving $DB_DIR (from the --db-dir argument they were started with).
own_dispatcher_pids() {
    local pid dir
    for pid in $(dispatcher_pids); do
        dir="$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | sed -n 's/^--db-dir=//p' | head -n 1)"
        [[ -n "$dir" && "$(readlink -f "$dir")" == "$(readlink -f "$DB_DIR")" ]] && echo "$pid"
    done
    return 0
}
# The web server counts as ours only if the PID in its file is alive and still runs overpass_http.py.
http_alive() {
    local pid
    [[ -s "$RUN_DIR/http.pid" ]] || return 1
    pid="$(cat "$RUN_DIR/http.pid")"
    kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qF "overpass_http.py --exec-dir"
}
prune_clients() {
    local f
    for f in "$RUN_DIR"/clients/*; do
        [[ -e "$f" ]] || continue
        kill -0 "$(basename "$f")" 2>/dev/null || rm -f "$f"
    done
}
answers() {
    [[ "$(curl -s -m 30 -o /dev/null -w '%{http_code}' \
        --data-urlencode 'data=[out:json][timeout:25];node(0,0,0.0001,0.0001);out;' "$URL/interpreter")" == 200 ]]
}

case "${1:-}" in
start)
    prune_clients
    if dispatcher_alive; then
        # Only one daemon can run per machine: never hand out one that serves another database. (Unset the
        # variables the client would otherwise take the socket folder from, so it asks the running daemon.)
        served=""
        for _ in $(seq 30); do
            served="$(env -u OVERPASS_DB_DIR -u OVERPASS_SOCKET_DIR "$EXEC_DIR/bin/dispatcher" --osm-base \
                --show-dir 2>/dev/null)" && break
            sleep 1
        done
        if [[ "$(readlink -f "${served:-/nonexistent}")" != "$(readlink -f "$DB_DIR")" ]]; then
            echo "The running Overpass daemon serves ${served:-an unknown database}, not $DB_DIR" \
                 "(only one daemon per machine)" >&2
            exit 1
        fi
    else
        # A daemon that died uncleanly (e.g. killed with its Slurm job) leaves its shared memory and socket behind,
        # and a new one refuses to start over them.
        rm -f "/dev/shm/$SHM_NAME" "$DB_DIR/$SHM_NAME"
        setsid nohup "$EXEC_DIR/bin/dispatcher" --osm-base --db-dir="$DB_DIR/" --allow-duplicate-queries=yes \
            >> "$RUN_DIR/dispatcher.log" 2>&1 8>&- &
    fi
    if ! http_alive; then
        setsid nohup "$PYTHON" "$HERE/overpass_http.py" --exec-dir "$EXEC_DIR" --port "$PORT" \
            >> "$RUN_DIR/http.log" 2>&1 8>&- &
        echo $! > "$RUN_DIR/http.pid"
    fi
    echo "$CLIENT" > "$RUN_DIR/clients/$CLIENT"
    for _ in $(seq 120); do
        if answers; then echo "$URL"; exit 0; fi
        sleep 1
    done
    rm -f "$RUN_DIR/clients/$CLIENT"
    echo "Local Overpass did not answer within 2 minutes; see $RUN_DIR/*.log" >&2
    exit 1
    ;;
stop)
    rm -f "$RUN_DIR/clients/$CLIENT"
    prune_clients
    if [[ -n "$(ls -A "$RUN_DIR/clients")" ]]; then
        echo "Local Overpass kept running for $(ls "$RUN_DIR/clients" | wc -l) other evaluation(s)."
        exit 0
    fi
    if http_alive; then kill "$(cat "$RUN_DIR/http.pid")"; fi
    rm -f "$RUN_DIR/http.pid"
    # Never stop a daemon that serves another database: another evaluation may be using it.
    if [[ -n "$(own_dispatcher_pids)" ]]; then
        "$EXEC_DIR/bin/dispatcher" --osm-base --terminate >> "$RUN_DIR/dispatcher.log" 2>&1 || true
        for _ in $(seq 30); do [[ -n "$(own_dispatcher_pids)" ]] || break; sleep 1; done
        if [[ -n "$(own_dispatcher_pids)" ]]; then kill $(own_dispatcher_pids); fi
    elif dispatcher_alive; then
        echo "Local Overpass web server stopped; the running daemon serves another database and was left running."
        exit 0
    fi
    echo "Local Overpass stopped."
    ;;
status)
    prune_clients
    echo "dispatcher: $(dispatcher_alive && echo running || echo stopped)"
    echo "web server: $(http_alive && echo "running at $URL" || echo stopped)"
    echo "evaluations using it: $(ls "$RUN_DIR/clients" | wc -l)"
    ;;
*)
    echo "Usage: $0 start|stop|status (with OVERPASS_DB_DIR set)" >&2
    exit 2
    ;;
esac
