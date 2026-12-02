#!/usr/bin/env bash
# User-launched d6 profile: three replicas on the six healthy, idle A6000 GPUs.
set -euo pipefail
export GPU_IDS="${GPU_IDS-0,1,2,3,4,5}"
export GPUS_PER_WORKER="${GPUS_PER_WORKER:-2}"
export CONFIG="${CONFIG:-configs/rtx6000.yaml}"
# A new worker topology needs new journals; preserve the two-worker d4 outputs.
export OUTPUT="${OUTPUT:-results/varloop-d6}"
export SMOKE_INPUT="${SMOKE_INPUT:-data/raw/smoke-d6.jsonl}"
export SMOKE_COUNT="${SMOKE_COUNT:-3}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_experiments.sh"
