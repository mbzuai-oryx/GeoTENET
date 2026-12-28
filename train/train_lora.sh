#!/usr/bin/env bash
# Train the planner or executor LoRA adapter on one GPU (data: DATA_PATH, output: OUTPUT_DIR; `geotenet train` sets them).
#   bash train/train_lora.sh <planner|executor> [config.yaml] [train.py options...]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"

ROLE="${1:-}"
case "$ROLE" in
  planner|executor) shift ;;
  *) echo "usage: bash train/train_lora.sh <planner|executor> [config.yaml] [extra train.py options...]" >&2; exit 2 ;;
esac
CONFIG="$HERE/configs/${ROLE}.yaml"
if [[ $# -gt 0 && "$1" == *.y*ml ]]; then
  CONFIG="$1"
  shift
fi

DATA_PATH="${DATA_PATH:-$REPO_ROOT/data/training/${ROLE}_train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/output/train/${ROLE}}"
TRAIN_PYTHON="${TRAIN_PYTHON:-python3}"
RESUME="${RESUME:-auto}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29621}"

[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 1; }
[[ -s "$DATA_PATH" ]] || { echo "Training data not found: $DATA_PATH" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

ARGS=("$CONFIG" --role "$ROLE" --data_files "$DATA_PATH" --output_dir "$OUTPUT_DIR")

# Resume from the newest checkpoint that has a Trainer state and an optimizer state.
if [[ "$RESUME" == auto ]]; then
  RESUME=""
  while IFS= read -r checkpoint; do
    if [[ -s "$checkpoint/trainer_state.json" && -s "$checkpoint/optimizer.pt" ]]; then
      RESUME="$checkpoint"
    fi
  done < <(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V)
elif [[ "$RESUME" == never ]]; then
  RESUME=""
fi
[[ -n "$RESUME" ]] && ARGS+=(--resume_from_checkpoint "$RESUME")

echo "Role:    $ROLE"
echo "Config:  $CONFIG"
echo "Data:    $DATA_PATH"
echo "Output:  $OUTPUT_DIR"
echo "Resume:  ${RESUME:-fresh run}"
echo "GPUs:    $NPROC_PER_NODE"

cd "$HERE"
exec "$TRAIN_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" \
  --master_port="$MASTER_PORT" "$HERE/train.py" "${ARGS[@]}" "$@"
