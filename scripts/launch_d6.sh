#!/usr/bin/env bash
# User-launched d6 profile: two replicas on GPUs 0/1 and 2/3.
set -euo pipefail
export GPU_IDS="${GPU_IDS-0,1,2,3}"
export GPUS_PER_WORKER="${GPUS_PER_WORKER:-2}"
export CONFIG="${CONFIG:-configs/rtx6000.yaml}"
# Fresh journals for the two-worker topology; keep earlier d4/d6 artifacts.
export OUTPUT="${OUTPUT:-results/varloop-d6-gpu0-3}"
export SMOKE_INPUT="${SMOKE_INPUT:-data/raw/smoke-d6-gpu0-3.jsonl}"
export SMOKE_COUNT="${SMOKE_COUNT:-2}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_experiments.sh"
