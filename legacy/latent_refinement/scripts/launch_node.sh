#!/usr/bin/env bash
# Edit the settings below, then run: bash scripts/launch_node.sh
# Environment variables can also override these defaults.
set -euo pipefail

# ---- Settings to edit --------------------------------------------------------
GPU_IDS="${GPU_IDS-0,1,2,3}"  # d4: idle in the Dec 2 terminal snapshot; recheck before use.
GPUS_PER_WORKER="${GPUS_PER_WORKER:-2}"  # 2 for 48 GB cards; 1 for 96 GB cards
STAGE="${STAGE:-screen}"  # smoke, screen, coda, gates, means, interventions, patches
CONFIG="${CONFIG:-configs/rtx6000.yaml}"
OUTPUT="${OUTPUT:-results/varloop}"
CANDIDATES="${CANDIDATES:-data/raw/candidates.jsonl}"
INPUT="${INPUT:-}"  # Empty selects candidates, smoke prompts, or cohorts by stage.
PYTHON="${PYTHON:-.venv/bin/python}"
CPU_THREADS="${CPU_THREADS:-4}"  # Per worker
RESUME="${RESUME:-0}"  # 1 resumes a matching interrupted run.
MODEL_ID="${MODEL_ID:-}"  # Empty uses CONFIG; set for flagship transfer.
PASSES="${PASSES:-}"  # Empty uses CONFIG; set to 4 or 5 for extrapolation.
MEANS="${MEANS:-}"  # Empty uses OUTPUT/means/control_means.pt for interventions.
PAIRS="${PAIRS:-}"  # Empty uses CANDIDATES for message-bank patches.

# Normally leave these settings unchanged for a single node.
NODES="${NODES:-1}"
NODE_RANK="${NODE_RANK:-0}"  # Unique zero-based rank when launching multiple nodes.
FINALIZE="${FINALIZE:-auto}"  # auto: merge on one node; 0: skip; 1: attempt merge.
DRY_RUN="${DRY_RUN:-0}"  # 1 prints commands without loading a model.
# ----------------------------------------------------------------------------

source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"

if [[ -z "${GPU_IDS//[[:space:]]/}" ]]; then
  echo "GPU_IDS is empty. Set the GPU IDs at the top of this script." >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export TOKENIZERS_PARALLELISM=false

run() {
  printf 'Running:'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}

# Preserve the previous explicit-CLI usage; finalization stays manual in this mode.
if (( $# )); then
  run "$PYTHON" -m inkling_interp.cli launch \
    --config "$CONFIG" --gpus-per-worker "$GPUS_PER_WORKER" \
    --nodes "$NODES" --node-rank "$NODE_RANK" --cpu-threads "$CPU_THREADS" "$@"
  exit 0
fi

case "$STAGE" in
  screen) INPUT="${INPUT:-$CANDIDATES}" ;;
  smoke) INPUT="${INPUT:-data/raw/smoke.jsonl}" ;;
  coda|gates|means|interventions|patches) INPUT="${INPUT:-$OUTPUT/cohorts.jsonl}" ;;
  *) echo "Unknown STAGE: $STAGE" >&2; exit 1 ;;
esac
case "$FINALIZE" in
  auto|0|1) ;;
  *) echo "FINALIZE must be auto, 0, or 1" >&2; exit 1 ;;
esac

common=(--config "$CONFIG" --input "$INPUT" --output "$OUTPUT")
if [[ -n "$MODEL_ID" ]]; then common+=(--model-id "$MODEL_ID"); fi
extra=(--gpus-per-worker "$GPUS_PER_WORKER" --cpu-threads "$CPU_THREADS"
       --nodes "$NODES" --node-rank "$NODE_RANK")
if [[ -n "$PASSES" ]]; then extra+=(--passes "$PASSES"); fi
if [[ "$RESUME" == 1 ]]; then extra+=(--resume); fi
if [[ "$STAGE" == interventions ]]; then
  extra+=(--means "${MEANS:-$OUTPUT/means/control_means.pt}")
fi
if [[ "$STAGE" == patches ]]; then extra+=(--pairs "${PAIRS:-$CANDIDATES}"); fi

if [[ "$DRY_RUN" != 1 ]]; then
  if ! command -v "$PYTHON" >/dev/null; then
    echo "Python not found: $PYTHON. Install the environment or edit PYTHON above." >&2
    exit 1
  fi
  if [[ ! -f "$INPUT" ]]; then
    echo "Input not found: $INPUT. Prepare candidates/smoke prompts or run screening first." >&2
    exit 1
  fi
fi

printf 'GPUs: %s | GPUs per worker: %s | Node: %s of %s | Stage: %s\n' \
  "$GPU_IDS" "$GPUS_PER_WORKER" "$NODE_RANK" "$NODES" "$STAGE"
run "$PYTHON" -m inkling_interp.cli launch "$STAGE" "${common[@]}" \
  "${extra[@]}"

if [[ "$FINALIZE" == 1 || ( "$FINALIZE" == auto && "$NODES" == 1 ) ]]; then
  run "$PYTHON" -m inkling_interp.cli finalize "$STAGE" "${common[@]}"
else
  echo "After every node finishes this stage, merge once from any node:"
  printf ' %q' "$PYTHON" -m inkling_interp.cli finalize "$STAGE" "${common[@]}"
  printf '\n'
fi
