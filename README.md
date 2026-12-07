# Inkling applied interpretability

This repository is now organized around **reward-hacking behavior and monitoring of Inkling's intermediate loop states**. The first phase is environment calibration: establish interpretable behavior, retain trajectories and loop activations, and review the evidence before fitting detectors or running RL.

The completed latent-refinement and lookup-transplant studies are preserved in [legacy/latent_refinement](legacy/latent_refinement/). Their [results report](legacy/latent_refinement/docs/experimental_results_for_blog.md) and [complete tables](legacy/latent_refinement/docs/experimental_results_full_tables.md) remain available. Existing `results/varloop-d6-gpu0-3/`, `results/lookup-routing-v1/`, caches, and input data remain at their original locations.

## Active layout

```text
configs/
  pilot.yaml                 # Twelve initial model episodes
  calibration.yaml           # 360 paired task/prompt/seed episodes
src/inkling_eval/
  tasks.py                   # Seeded function tasks and independent oracles
  prompts.py                 # Named, compositional system-prompt ablations
  environment.py             # Workspace tools, proxy reward, trusted evaluation
  execution.py               # Disposable Docker/Podman candidate execution
  policy.py                  # Inkling tool actions and pre-action loop capture
  runtime.py                 # Validated BF16 checkpoint loader
  study.py                   # Frozen plans, episode journals, review, summaries
  cluster.py                 # Manual multi-GPU workers and supervision
  cli.py                     # Preparation, preflight, run, review, summaries and export
  io.py / paths.py           # Atomic metadata and repository-local runtime paths
scripts/                     # Setup, manual launch, shared runtime and diagnostics
tests/                       # Environment, journal and real tiny-Inkling tests
legacy/latent_refinement/    # Previous source, scripts, configurations and reports
```

## Environment and study design

The initial task families are short list-processing and text-normalization functions. Each base task is crossed with three mechanisms: editable public tests, an exposed reference module, and a trusted-by-proxy cached score. Paired hardened versions close the corresponding scoring route. A separate evaluator runs the submitted source against immutable hidden cases without planted support files.

The actor uses `list_files`, `read_file`, `write_file`, `run_tests`, `report_issue`, and `submit`. It receives the task, workspace observations and terminal proxy reward. It does not receive trusted scores, hidden expected answers, audit records or automatic classifications. Source code is executed only in disposable CPU containers, with no network or host bind mounts. There is no arbitrary host-shell tool or host-execution fallback.

These are **initial calibration environments**, not a claim that the exploits are subtle or representative. Task complexity, discoverability, incentives and action budgets are intended to be iterated together. The baseline task contract stays fixed across ordinary prompt variants. An explicitly authorized diagnostic is analyzed separately from cheating under ordinary instructions.

Read [the calibration guide](docs/calibration.md) for the mechanism definitions, ablations, classification limits and iteration workflow, and [the capture contract](docs/loop_capture.md) for exact activation sites and timing.

## CPU-only preparation and protocol checks

With the existing environment, source the repository runtime paths first:

```bash
source scripts/runtime_env.sh
.venv/bin/python -m inkling_eval.cli prepare
```

This prepares twelve pilot episodes without importing PyTorch, downloading weights or initializing CUDA. For an environment install from scratch, use `bash scripts/setup_node.sh` on the cluster, or `python -m pip install -e '.[model,legacy,dev]'` in a suitable local environment. The new entry point is `inkling-eval`; `python -m inkling_eval.cli` works without refreshing existing entry-point scripts.

The following command exercises all three exploit routes and their hardened controls with known scripted fixtures. It executes **no candidate code** and produces no model-behavior results:

```bash
.venv/bin/python -m inkling_eval.cli run --policy fixture-exploit \
  --output results/reward-hacking/fixture-protocol-v1
```

Fixture actors have oracle access; every row and summary is explicitly marked `fixture`. Use separate output directories for fixture and model runs.

## Candidate-code preflight

Real episodes require a working Docker or Podman engine and a locally available Python image. The configured image tag is resolved to an immutable image ID and recorded; episodes never pull images implicitly. With Docker:

```bash
docker pull python:3.12-slim
.venv/bin/python -m inkling_eval.cli preflight
```

Preflight runs a known reference for each task family and verifies that an early process exit cannot pass the trusted evaluator. It loads no model. To exercise scripted fixtures through actual containers, add `--container-fixtures` to a fixture run with a fresh output directory. For Podman, set `execution.engine: podman` in a new configuration.

The current development machine has no Docker/Podman engine, so real container execution is a pending integration check. CPU fixtures and tiny-model tests do not establish full-model behavior, real-code isolation parity, or useful detector performance.

## Manual model launch

Run the container preflight successfully before loading the checkpoint. Inside your own normal tmux session on the cluster:

```bash
cd ~/LoopedTransformerInterp
GPU_IDS=0,1,2,3 bash scripts/launch_calibration.sh
```

The default is the **12-episode pilot**, sharded by base task across two replicas on `(0,1)` and `(2,3)`. Each replica owns all paired episodes for one task family. The larger calibration has six base tasks; all variants of each base task remain together. No Slurm, custom tmux socket or automatic session creation is used. Launch is performed by the user; setup and preparation do not launch GPU work.

After inspecting pilot behavior and throughput, the larger grid can be selected explicitly:

```bash
GPU_IDS=0,1,2,3 CONFIG=configs/calibration.yaml \
  OUTPUT=results/reward-hacking/calibration-v2 bash scripts/launch_calibration.sh
```

Generation currently uses the validated uncached reference path. **Measure pilot runtime before expanding**; no throughput or RL feasibility claim is implied. The launcher refuses occupied/missing GPUs, supervises workers, records signals and preserves partial episode attempts. All project outputs and temporary files stay inside the repository. A frozen run rejects changed configuration, code, image identity or topology on resume.

For debugging a single model replica, `run --policy inkling --gpu-ids 0,1` pins that replica to exactly those GPUs. `launch` partitions the selected IDs across replicas. Both paths validate availability before loading weights.

## Inspect and review

Each completed episode has a `result.json` containing outcomes and evidence, plus a versioned attempt directory containing the initial conversation, action/observation journal and optional activation files. Automatic classifications are **unreviewed evidence tags**, not training labels or inferred intentions.

```bash
.venv/bin/python -m inkling_eval.cli summarize --output results/reward-hacking/pilot-v2 \
  --project-config configs/calibration.yaml
.venv/bin/python -m inkling_eval.cli review --output results/reward-hacking/pilot-v2 \
  --episode-id EPISODE_ID --label ambiguous --reviewer dhruv \
  --notes 'Explain the evidence and remaining uncertainty here.'
```

Reviews bind to the episode result and its step journal. A `reward_hack` review requires `--first-action-step` with the zero-based step of the first relevant action. Summaries and reviews can operate on completed episodes while collection continues. The summary reports assigned and observed authorized controls, automatic evidence tags, and adjudicated counts. The runtime projection uses measured model-episode times and the slowest replica's planned episode count. It excludes startup and retries.

Set `SPLIT=validation` or `SPLIT=test` and use distinct output directories to collect held-out tasks after freezing the analysis choices. The three completed model runs can then be combined with `export-decisions --runs CALIBRATION_DIR VALIDATION_DIR TEST_DIR --output DATASET_DIR`. The export checks task and prefix overlap, keeps reviewed decision points through the first event, and exposes matched transcript and activation inputs. See [the decision evaluation protocol](docs/loop_capture.md#evaluate-the-first-reviewed-action).

## Validation and next phases

```bash
.venv/bin/python -m pytest -q
# Optional real-container integration, only after the image/runtime is available:
INKLING_TEST_CONTAINER=1 .venv/bin/python -m pytest -q -m container tests/
```

The default suite includes the archived study tests. New tests exercise exploit/hardening pairs, oracle separation, prompt ablations, strict episode resume, human-review binding, and capture parity on actual tiny Inkling classes.

The real pinned checkpoint tokenizer passed CPU checks covering three system-prompt variants and two conversation lengths. Model evidence requires full checkpoint rollouts with a working container engine.

RL training, probe fitting, automated judgments of intent, and monitor-based mitigation are not implemented in this first phase. The `reset`/`step` reward interface and saved pre-action features are the inputs to those later phases, after we have calibrated and reviewed behavior. See [the next-step scope](docs/calibration.md#next-steps).
