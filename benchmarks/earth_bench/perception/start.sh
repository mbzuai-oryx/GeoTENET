#!/bin/bash
# Earth-Bench's live perception services (CPU, one process per model, ports EARTH_PERCEPTION_PORT_BASE + 0..7).
#   benchmarks/earth_bench/perception/start.sh start|stop --state DIR [--timeout SECONDS]   |   start.sh status
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../../scripts/lib.sh"
ACTION="${1:-}"; shift || true
STATE="" TIMEOUT=1800
while [[ $# -gt 0 ]]; do
    case "$1" in
        --state) STATE="$2"; shift 2 ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
geotenet_init
BASE="$EARTH_PERCEPTION_PORT_BASE" HOST="$EARTH_PERCEPTION_HOST"
# Port +4 (Strip R-CNN) is not served: its weights are not public, so that tool fails with a connection error.
#        name        port offset  env variable
SERVICES=("sam2 0 GEOTENET_ENV_EARTH_SPECIALISTS" "remotesam 1 GEOTENET_ENV_EARTH_REMOTESAM"
          "instructsam 2 GEOTENET_ENV_EARTH_INSTRUCTSAM" "remoteclip 3 GEOTENET_ENV_EARTH_INSTRUCTSAM"
          "sm3det 5 GEOTENET_ENV_EARTH_SM3DET" "changeos 6 GEOTENET_ENV_EARTH_SPECIALISTS" "mscn 7 GEOTENET_ENV_EARTH_REMOTESAM")

status() {
    local row name offset
    for row in "${SERVICES[@]}"; do
        read -r name offset _ <<<"$row"
        if curl -sf -m 5 -o /dev/null "http://$HOST:$((BASE + offset))/health"; then
            echo "up    $name  $HOST:$((BASE + offset))"
        else
            echo "down  $name  $HOST:$((BASE + offset))"
        fi
    done
}

case "$ACTION" in
    status) status; exit 0 ;;
    start|stop) : "${STATE:?--state DIR is required}" ;;
    *) sed -n '2,3p' "$0"; exit 2 ;;
esac
mkdir -p "$STATE"
STATE="$(cd "$STATE" && pwd)"

if [[ "$ACTION" == stop ]]; then
    [[ -f "$STATE/perception.env" ]] || { echo "no perception services recorded in $STATE"; exit 0; }
    # shellcheck disable=SC1091
    source "$STATE/perception.env"
    for pid in ${PERCEPTION_PIDS:-}; do
        stop_group "$pid"
    done
    mv "$STATE/perception.env" "$STATE/perception.env.stopped.$(date +%s)"
    exit 0
fi

if [[ -f "$STATE/perception.env" ]]; then
    # shellcheck disable=SC1091
    if (source "$STATE/perception.env"; for pid in ${PERCEPTION_PIDS:-}; do kill -0 "$pid" 2>/dev/null && exit 0; done; exit 1); then
        echo "$STATE/perception.env records running services; stop them first" >&2; exit 1
    fi
    mv "$STATE/perception.env" "$STATE/perception.env.stale.$(date +%s)"   # left by a run that was killed
fi
for row in "${SERVICES[@]}"; do
    read -r name offset _ <<<"$row"
    if curl -sf -m 5 -o /dev/null "http://$HOST:$((BASE + offset))/health"; then
        echo "port $((BASE + offset)) already answers (another run's $name service?): use another --port-base" >&2
        exit 1
    fi
done
for path in "$EARTH_AGENT_DIR/benchmark/model_results.csv" "$EARTH_SAM2_CHECKPOINT" \
            "$EARTH_MODELS_DIR/weights/RemoteSAMv1.pth" "$EARTH_MODELS_DIR/weights/directsam_entityseg/model.safetensors" \
            "$EARTH_MODELS_DIR/weights/remoteclip/RemoteCLIP-ViT-B-32.pt" \
            "$EARTH_MODELS_DIR/weights/SM3Det_convnext_b/iter_33468.pth" "$EARTH_MODELS_DIR/weights/mscn/AID_0_97.14.pth" \
            "$EARTH_MODELS_DIR/torch_home/hub/checkpoints/changeos_r101.pt"; do
    [[ -e "$path" ]] || { echo "Missing $path (run: geotenet setup --only models --benchmark earth_bench; see README.md)" >&2; exit 1; }
done
mkdir -p "$STATE/perception_logs" "$STATE/perception_cwd"
PIDS=""
for row in "${SERVICES[@]}"; do
    read -r name offset envvar <<<"$row"
    py="$(env_python "${!envvar}")"
    [[ -x "$py" ]] || { echo "Missing environment ${!envvar} ($py; benchmarks/earth_bench/setup.sh envs)" >&2; exit 1; }
    # -I: no PYTHONPATH / user site; the services put their own code folders on sys.path. CPU only.
    # The working folder is an empty one (the services chdir to the Earth-Agent checkout once loaded).
    ( cd "$STATE/perception_cwd" && exec env -u PYTHONPATH -u PROJ_LIB -u PROJ_DATA -u GDAL_DATA CUDA_VISIBLE_DEVICES= \
          OMP_NUM_THREADS=32 TORCH_HOME="$EARTH_MODELS_DIR/torch_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
          setsid "$py" -I "$HERE/${name}_service.py" --port "$((BASE + offset))" ) > "$STATE/perception_logs/$name.log" 2>&1 &
    PIDS+="$! "
done
printf 'export PERCEPTION_PIDS=%q\n' "$PIDS" > "$STATE/perception.env"
echo "Waiting for the perception services (CPU model loading takes a few minutes)..."
for row in "${SERVICES[@]}"; do
    read -r name offset _ <<<"$row"
    wait_http "http://$HOST:$((BASE + offset))/health" "$TIMEOUT" || {
        echo "$name did not start; see $STATE/perception_logs/$name.log" >&2; exit 1; }
    echo "$name ready on $HOST:$((BASE + offset))"
done
