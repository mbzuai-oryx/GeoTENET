#!/bin/bash
# Example Slurm job: one shard of an evaluation on one GPU (fill in the partition; submit one job per shard).
#   for i in 0 1 2 3; do sbatch --export=ALL,BENCHMARK=openearthagent,SHARDS=4,SHARD=$i scripts/slurm/eval.sbatch; done
#SBATCH --job-name=geotenet_eval
#SBATCH --partition=<PARTITION>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=geotenet_eval_%j.out
set -euo pipefail
: "${BENCHMARK:?}" "${SHARDS:?}" "${SHARD:?}"
cd "$SLURM_SUBMIT_DIR"
# The job's GPU is Slurm's CUDA_VISIBLE_DEVICES (device 0 where Slurm constrains devices); jobs that share a node need separate port blocks. A job that hits its time
# limit can be submitted again: the shard resumes from its checkpoint. Score once every shard is done:
#   geotenet score --benchmark "$BENCHMARK" --out <output>/"$BENCHMARK"
geotenet eval --benchmark "$BENCHMARK" --shards "$SHARDS" --shard "$SHARD" --gpu "${CUDA_VISIBLE_DEVICES:-0}" \
    --port-base "$((20001 + (SLURM_JOB_ID % 64) * 64))"
