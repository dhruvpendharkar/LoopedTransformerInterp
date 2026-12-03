#!/usr/bin/env bash
# Start manually inside your normal tmux session. Uses every currently free,
# healthy 48 GB GPU on the node, grouped into replicas of at least two GPUs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"
GPU_IDS="${GPU_IDS:-auto}"
CPU_THREADS="${CPU_THREADS:-8}"
CONFIG="${CONFIG:-configs/lookup_routing.yaml}"
DATA="${DATA:-data/lookup-routing-v1}"
OUTPUT="${OUTPUT:-results/lookup-routing-v1}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'CPU preview: GPU_IDS=%s; CPU_THREADS=%s; CONFIG=%s; DATA=%s; OUTPUT=%s\n' \
    "$GPU_IDS" "$CPU_THREADS" "$CONFIG" "$DATA" "$OUTPUT"
  echo "Would run: prepare/tokenizer audit -> node plan -> pilot -> quality gate -> main -> family bootstrap"
  exit 0
fi
mkdir -p logs
log="logs/lookup-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1
trap 'status=$?; echo "Lookup pipeline exited status=$status at $(date -u +%FT%TZ)"' EXIT
trap 'echo "Lookup pipeline received SIGTERM" >&2; exit 143' TERM
trap 'echo "Lookup pipeline received SIGINT" >&2; exit 130' INT
echo "Pipeline log: $REPO_ROOT/$log"
.venv/bin/python -m inkling_interp.lookup_cli pipeline --config "$CONFIG" --data "$DATA" \
  --output "$OUTPUT" --gpu-ids "$GPU_IDS" --cpu-threads "$CPU_THREADS"
