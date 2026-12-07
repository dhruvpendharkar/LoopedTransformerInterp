#!/usr/bin/env bash
# Start manually in your normal tmux session. No scheduler or custom tmux socket.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"
GPU_IDS="${GPU_IDS-0,1,2,3}"
if [[ -z "$GPU_IDS" ]]; then
  echo "GPU_IDS is empty; select GPU IDs explicitly." >&2
  exit 1
fi
CONFIG="${CONFIG:-configs/pilot.yaml}"
OUTPUT="${OUTPUT:-results/reward-hacking/pilot-v2}"
CPU_THREADS="${CPU_THREADS:-8}"
GPUS_PER_WORKER="${GPUS_PER_WORKER:-2}"
split_args=()
if [[ -n "${SPLIT:-}" ]]; then
  split_args=(--split "$SPLIT")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'Manual model calibration: GPUs=%s; group size=%s; config=%s; output=%s; split=%s\n' \
    "$GPU_IDS" "$GPUS_PER_WORKER" "$CONFIG" "$OUTPUT" "${SPLIT:-from config}"
  echo "Would run: CPU container preflight -> paired episodes -> loop capture -> calibration summary"
  exit 0
fi
mkdir -p logs
log="logs/calibration-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1
trap 'status=$?; echo "Calibration exited status=$status at $(date -u +%FT%TZ)"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
.venv/bin/python -m inkling_eval.cli preflight --config "$CONFIG" --output "$OUTPUT" ${split_args[@]+"${split_args[@]}"}
.venv/bin/python -m inkling_eval.cli launch --config "$CONFIG" --output "$OUTPUT" \
  --gpu-ids "$GPU_IDS" --gpus-per-worker "$GPUS_PER_WORKER" --cpu-threads "$CPU_THREADS" ${split_args[@]+"${split_args[@]}"}
