#!/usr/bin/env bash
# Run this yourself inside tmux, after setup_node.sh. No scheduler is required.
set -euo pipefail

# Edit these settings or override them when invoking the script.
export GPU_IDS="${GPU_IDS-0,1,2,3}"  # d4: two replicas on (0,1) and (2,3).
export GPUS_PER_WORKER="${GPUS_PER_WORKER:-2}"
export CONFIG="${CONFIG:-configs/rtx6000.yaml}"
export OUTPUT="${OUTPUT:-results/varloop}"
export CANDIDATES="${CANDIDATES:-data/raw/candidates.jsonl}"
export PYTHON="${PYTHON:-.venv/bin/python}"
export RESUME="${RESUME:-1}"
export CPU_THREADS="${CPU_THREADS:-4}"
export DRY_RUN="${DRY_RUN:-0}"
export NODES=1 NODE_RANK=0 FINALIZE=1
COUNT="${COUNT:-2000}"  # Each answer format: 4000 total prompts by default.
SMOKE_INPUT="${SMOKE_INPUT:-data/raw/smoke.jsonl}"
SMOKE_COUNT="${SMOKE_COUNT:-2}"

source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"
run() {
  printf 'Running:'; printf ' %q' "$@"; printf '\n'
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}

if [[ "$DRY_RUN" != 1 ]]; then
  if [[ ! -x "$PYTHON" ]]; then
    echo "Run bash scripts/setup_node.sh first." >&2
    exit 1
  fi
  mkdir -p logs data/raw
  log="logs/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
  exec > >(tee -a "$log") 2>&1
  echo "Log: $REPO_ROOT/$log"
  trap 'status=$?; printf "Run exited: status=%s at %s\n" "$status" "$(date -u +%FT%TZ)"' EXIT
  # Without explicit signal exits, Bash can report the last successful command's
  # status (zero) in EXIT even though the pipeline was terminated.
  trap 'echo "Run received SIGTERM" >&2; exit 143' TERM
  trap 'echo "Run received SIGINT" >&2; exit 130' INT
fi
echo "Repository: $REPO_ROOT | GPUs: $GPU_IDS | GPUs per worker: $GPUS_PER_WORKER"

# INPUT/MEANS/PAIRS/PASSES from a previous single-stage shell must not leak in.
unset INPUT MEANS PAIRS PASSES
if [[ ! -f "$CANDIDATES" ]]; then
  run "$PYTHON" -m inkling_interp.cli generate --count "$COUNT" --seed 42 \
    --answer-format choice --output data/raw/choice.jsonl
  run "$PYTHON" -m inkling_interp.cli generate --count "$COUNT" --seed 43 \
    --answer-format direct --output data/raw/direct.jsonl
  run "$PYTHON" -m inkling_interp.cli combine data/raw/choice.jsonl data/raw/direct.jsonl \
    --output "$CANDIDATES"
fi
if [[ ! -f "$SMOKE_INPUT" ]]; then
  run "$PYTHON" -m inkling_interp.cli sample --input "$CANDIDATES" --count "$SMOKE_COUNT" \
    --output "$SMOKE_INPUT"
fi

# Download once before the replicas start. No weights are loaded into CUDA here.
run "$PYTHON" -c '
import sys, yaml
from huggingface_hub import snapshot_download
c = yaml.safe_load(open(sys.argv[1]))["model"]
snapshot_download(repo_id=c["id"], revision=c["revision"])
' "$CONFIG"

for stage in smoke screen coda gates means interventions patches; do
  if [[ "$stage" == coda && "$DRY_RUN" != 1 ]]; then
    # Strict selection can produce no matched controls. Stop with a useful report
    # rather than starting many model loads or weakening the experimental cohort.
    "$PYTHON" -c '
import collections, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
counts = collections.Counter(json.loads(line)["cohort"] for line in p.read_text().splitlines())
print("Selected cohorts:", dict(counts), flush=True)
if not counts["Loop-Required"] or not counts["Loop-Invariant"]:
    raise SystemExit("Need Loop-Required targets and matched Loop-Invariant controls. Inspect "
                     + str(p.parent / "cohort_report.json") + " and expand the candidate pool.")
' "$OUTPUT/cohorts.jsonl"
  fi
  echo "Stage: $stage | $(date -u +%FT%TZ)"
  if [[ "$stage" == smoke ]]; then
    STAGE="$stage" INPUT="$SMOKE_INPUT" bash scripts/launch_node.sh
  else
    STAGE="$stage" bash scripts/launch_node.sh
  fi
done
run "$PYTHON" -m inkling_interp.cli analyze --run "$OUTPUT" --output "$OUTPUT/analysis"
echo "Finished. Results: $REPO_ROOT/$OUTPUT"
