# Inkling latent refinement experiments

An inference and mechanistic interpretability implementation of [the research plan](latent_reasoning_via_looping_in_inkling_2_mini.md). It screens native pass counts, constructs contrastive cohorts, reads intermediate states with Coda-Lens, records cross-pass gates/routing, and performs causal interventions. No fine-tuning is required by the plan.

The implementation uses native PyTorch hooks on the Transformers modules listed in the plan. This permits direct activation edits and tests against the actual model implementation without depending on NNsight tracing semantics. NNsight is an optional dependency for additional interactive work. The text-only loader uses the checkpoint tokenizer and chat template without loading an image processor.

## Install on the cluster

For a single-node run with everything stored inside the checkout, see
[the node launch instructions](docs/cluster_launch.md). `scripts/setup_node.sh`
installs the environment and runs CPU tests; `scripts/run_experiments.sh` runs
smoke, screening, and the mechanistic stages in order when you launch it yourself.
The defaults select GPUs **0,1,2,3**, which appeared idle on d4 in the December 2
terminal snapshot. Recheck availability immediately before launching.

For d6, use `scripts/launch_d6.sh`: GPUs **0–3**, two two-GPU workers, and a
fresh `results/varloop-d6-gpu0-3/` directory. GPUs 4–6 are reserved for the user's
other project. `scripts/tmux_session.sh` creates or
reattaches a session on your normal tmux server and preserves dead panes.
Manual `tmux new -s inkling-d6` / `tmux attach -t inkling-d6` work too.
Launch the GPU script yourself inside the session.

Use Python 3.11+ and install the PyTorch CUDA wheel appropriate to your cluster's GPU generation and driver. Then:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,dev]'
python -m pytest -q
```

Transformers is pinned to the published `5.24.0` release used by public Inkling interpretability projects. It includes `inkling2_loop` and the checkpoint's NVFP4/MXFP8-to-floating-point conversion. The loader requests BF16, preserves the architecture's designated FP32 modules, and explicitly selects reference attention and MoE experts with Hub kernel replacements disabled. It rejects bitsandbytes and alternate quantization overrides, checks expert weights are floating point, and fails if automatic placement spills to CPU/disk.

Edit `configs/eval_tasks.yaml` for your memory budget and maximum prompt length. Pin `model.revision` to a Hugging Face commit before a production run. A resolved model commit and package versions are saved with every worker's outputs.

| Hardware | Starting configuration |
| --- | --- |
| RTX 6000 Ada, 48 GB | `--gpus-per-worker 2`, `max_memory_gib: 44` |
| RTX PRO 6000 Blackwell, 96 GB | `--gpus-per-worker 1`, `max_memory_gib: 88` |
| Earlier RTX 6000 generations | Check BF16 support and available memory; the loader requires native BF16 |

These are starting budgets, not measured memory guarantees. Longer prompts, eager attention, and checkpoint loading need headroom. Run the smoke test before screening thousands of examples.

## Prepare candidates and smoke-test

Choice labels give strict, single-token targets. Direct answers support bridge probes in the same answer space; multi-token direct answers are excluded from strict cohorts and recorded in the exclusion report.

```bash
inkling-experiment generate --count 2000 --answer-format choice --output data/raw/choice.jsonl
inkling-experiment generate --count 2000 --seed 43 --answer-format direct --output data/raw/direct.jsonl
inkling-experiment combine data/raw/choice.jsonl data/raw/direct.jsonl --output data/raw/candidates.jsonl
inkling-experiment sample --input data/raw/choice.jsonl --count 2 --output data/raw/smoke.jsonl
CUDA_VISIBLE_DEVICES=0,1 inkling-experiment run smoke \
  --input data/raw/smoke.jsonl --output results/smoke
```

Inspect `results/smoke/smoke/rank-00000.jsonl`: rendered prompts, zero-effort signal, answer IDs, gate counts, Coda/native parity, identity ablations, and self-bank patch checks. The current checkpoint template can omit the assistant generation header; `assistant_prefill: auto` adds the assistant **text** header when needed. A reasoning/special token predicted at the answer boundary aborts the run for inspection.

Import real benchmark records to cover the fourth task family and validate synthetic findings:

```bash
# Local JSONL with official benchmark field names:
inkling-experiment import-data --source gpqa --local-jsonl /shared/gpqa_diamond.jsonl --output data/raw/gpqa.jsonl
# Or supply an accessible HF dataset ID and its correct subset/split:
inkling-experiment import-data --source bbh --dataset DATASET_ID \
  --subset tracking_shuffled_objects_three_objects --split test --output data/raw/bbh.jsonl
```

Adapters are provided for GPQA, MMLU-Pro, BBH, and MuSiQue. Dataset access, licensing, and source selection remain explicit; nothing downloads gated benchmarks automatically. See [the experiment guide](docs/experiments.md) for formats and coverage.

## Edit and run the launch script

Open `scripts/launch_node.sh` and edit the settings at the top. For example:

```bash
GPU_IDS="0,1,2,3"
GPUS_PER_WORKER=2
STAGE="screen"
OUTPUT="results/varloop"
CANDIDATES="data/raw/candidates.jsonl"
```

From the repository root, run:

```bash
bash scripts/launch_node.sh
```

This selects GPUs 0, 1, 2, and 3 and starts two workers, each sharing two GPUs. It waits for both workers and finalizes the stage after they succeed. GPU visibility is set before torch is imported. You can preview the commands with `DRY_RUN=1 bash scripts/launch_node.sh`.

The script defaults to `configs/rtx6000.yaml`: the pinned research checkpoint and
a 36 GiB budget per GPU. The shared `scripts/runtime_env.sh` puts Hugging Face,
PyTorch, Triton, pip/uv, CUDA, and Matplotlib caches and temporary files inside
the repository, overriding inherited cache locations. Runtime directories must
be real directories, so the old `.venv` symlink to external storage is rejected.

After screening, change `STAGE` to `coda`, `gates`, `means`, `interventions`, or `patches` and rerun. `INPUT` defaults to the candidate file for screening, `data/raw/smoke.jsonl` for smoke tests, and `OUTPUT/cohorts.jsonl` for later stages. Interventions automatically use `OUTPUT/means/control_means.pt`, so run `means` first; patches use the candidate file for donors. Override `INPUT`, `MEANS`, or `PAIRS` in the script if needed.

Other editable settings include `CONFIG`, `PYTHON`, `CPU_THREADS`, `MODEL_ID`, `PASSES`, and `RESUME`. Set `RESUME=1` to continue an interrupted run. Settings also accept environment overrides, for example:

```bash
GPU_IDS=0,1 STAGE=smoke OUTPUT=results/smoke bash scripts/launch_node.sh
```

The underlying CLI remains available if you prefer explicit commands. When CLI arguments are passed to `launch_node.sh`, it forwards them to `launch`; finalization is manual in that mode.

## Explicit CLI workflow

```bash
# Four allocated 48 GB GPUs -> two independent two-GPU model replicas.
export CUDA_VISIBLE_DEVICES=0,1,2,3
inkling-experiment launch screen --gpus-per-worker 2 \
  --input data/raw/candidates.jsonl --output results/varloop
inkling-experiment finalize screen --input data/raw/candidates.jsonl --output results/varloop

# Run each stage, then finalize after all workers finish.
for stage in coda gates means; do
  inkling-experiment launch "$stage" --gpus-per-worker 2 \
    --input results/varloop/cohorts.jsonl --output results/varloop
  inkling-experiment finalize "$stage" \
    --input results/varloop/cohorts.jsonl --output results/varloop
done

inkling-experiment launch interventions --gpus-per-worker 2 \
  --input results/varloop/cohorts.jsonl --output results/varloop \
  --means results/varloop/means/control_means.pt
inkling-experiment finalize interventions --input results/varloop/cohorts.jsonl --output results/varloop

inkling-experiment launch patches --gpus-per-worker 2 \
  --input results/varloop/cohorts.jsonl --output results/varloop --pairs data/raw/candidates.jsonl
inkling-experiment finalize patches --input results/varloop/cohorts.jsonl --output results/varloop
inkling-experiment analyze --run results/varloop --output results/varloop/analysis
```

`means` selects only matched `Loop-Invariant` controls. Its merged output becomes a model-specific calibration file. Omit `--means` to run all other interventions without mean-message ablation. Keep it for the complete planned dissociation experiment.

Use `--resume` with the same input, code, config, GPU grouping, and node count after preemption. Workers flush and fsync one complete record per prompt; finalization checks manifests, duplicates, and complete ID coverage. It does not silently accept missing ranks or missing examples.

## Multiple nodes without a scheduler

For a single node, leave `NODES=1` and `NODE_RANK=0`. To distribute one stage across multiple nodes, run the script separately on each node with a unique zero-based rank. Use the same code, config, input, output directory on a shared filesystem, and number of selected GPUs per node. Each node may use different physical GPU IDs.

```bash
# Run on the first node:
GPU_IDS=0,1,2,3 NODES=2 NODE_RANK=0 bash scripts/launch_node.sh

# Run on the second node:
GPU_IDS=2,3,4,5 NODES=2 NODE_RANK=1 bash scripts/launch_node.sh
```

These settings can also be edited directly in each node's launch script. Each launcher exposes disjoint GPU groups to its workers. Model layers are distributed within a group using Accelerate `device_map="auto"`; prompts are sharded across groups and nodes. No scheduler or distributed rendezvous is required.

For multiple nodes, the script leaves merging manual. After **every node** finishes the current stage, run the printed `finalize` command once, for example:

```bash
.venv/bin/python -m inkling_interp.cli finalize screen \
  --input data/raw/candidates.jsonl --output results/varloop
```

Finish and merge each stage before starting the next one. The merge checks all worker manifests and expected prompt IDs. Set `FINALIZE=0` if you also want manual merging for a single-node run.

## Transfer and additional passes

Use a fresh result directory and the same filtered cohort:

```bash
inkling-experiment launch coda --gpus-per-worker 2 \
  --input results/varloop/cohorts.jsonl --output results/flagship \
  --model-id thinkingmachines/Inkling-2-Mini
inkling-experiment finalize coda --input results/varloop/cohorts.jsonl --output results/flagship \
  --model-id thinkingmachines/Inkling-2-Mini

# Run gates, means, interventions, and patches similarly; regenerate means for this model.
inkling-experiment launch gates --gpus-per-worker 2 --passes 5 \
  --input results/varloop/cohorts.jsonl --output results/t5
inkling-experiment finalize gates --input results/varloop/cohorts.jsonl --output results/t5
```

`--passes 4/5` supports Coda and gate readouts; Coda chooses the corresponding six-layer visit boundaries automatically. Use separate output directories for each model/pass configuration. For transfer, use a separate config if you pinned the varloop checkpoint revision: the flagship needs its own revision.

For the notebook, install `python -m pip install -e ".[notebooks]"` and open `notebooks/analysis_figures.ipynb`.

[Component-by-component experiment mapping, output schemas, analysis interpretation, and validation limits](docs/experiments.md).

[Loader comparison with public interpretability projects and standalone loading diagnostics](docs/loader_audit.md).

[Controlled node/CUDA/Transformers/Inkling comparisons and signal recording](docs/cluster_diagnostics.md).

[New crossed-donor lookup study: GPUs 0–3, pilot quality gates, content-versus-answer-copying interventions, and family-level evaluation](docs/lookup_routing_study.md).

[Complete results for the blog: tables, methodology, interpretation, and limitations from both experiment rounds](docs/experimental_results_for_blog.md), with [full statistical tables](docs/experimental_results_full_tables.md).
