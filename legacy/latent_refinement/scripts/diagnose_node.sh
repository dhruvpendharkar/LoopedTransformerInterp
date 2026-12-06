#!/usr/bin/env bash
# Run manually inside your normal tmux session. No experiment runner is imported.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"
export CUDA_VISIBLE_DEVICES="${GPU_IDS-0,1}"
export OMP_NUM_THREADS="${CPU_THREADS:-4}"
exec .venv/bin/python scripts/diagnose_cluster.py "$@"
