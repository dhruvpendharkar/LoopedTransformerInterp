# Implementation and experiment guide

## Components and their experimental roles

| Component | What it implements | Connection to the research plan |
| --- | --- | --- |
| `configs/eval_tasks.yaml` | Model ID/revision, GPU memory cap, prompt limit, single-token policy, cohort thresholds, visit schedule, intervention scope and scales | Defines shared assumptions for all phases; avoids changing filtering thresholds between workers |
| `src/inkling_interp/model_wrapper.py` | BF16 loader, architecture hook validation, assistant answer boundary, explicit zero reasoning effort, pass-count context, no-cache forwards, full-target teacher forcing | Setup and sanity checks; native T=1/2/3 comparisons; prevents CoT and token-boundary confounds |
| `datasets.py` | Paired nested arithmetic, directed BFS, uniquely solved ordering tasks, contextual two-hop retrieval, choice/direct answer variants; four external adapters | Candidate pools, bridge annotations, controlled task difficulty, minimal-pair donors, real-task generalization |
| `metrics.py` | FP32 full-vocabulary probability, margin, entropy, rank, Top-5, tracked draft/bridge metrics, signed input shares | Screening and observational H1/H2/H3 signatures |
| `cohorts.py` | Strict four-way classification, Flip@2/3, confidence/uncertainty annotations, domain, answer-format, and prompt-length control matching without replacement | Contrastive cohorts before mechanistic analysis; noise rejection by margins |
| `coda_lens.py` | Full-sequence activation snapshots, replay through layers 18–23, native final block mix/norm/head/logit softcap, native-run parity checks | Phase 1 draft/answer/bridge trajectories and cross-check of lens distortion |
| `gate_logger.py` | Post-tanh forget/message values, norms/ratio, signed means, gated write norms, message retrieval weights, current/Block2/Block3 shares | Phase 2 erasure versus write dynamics and Goodfire-style decomposition |
| `interventions.py` | Selective no-erase, channel-specific gated-write suppression, message scaling, mean gated-write replacement; bank capture and patching | Phase 3 causal tests, clean/corrupted pairs, sequential pass bottlenecks |
| `runner.py` | Per-prompt experiment stages, control-mean calibration, provenance, failure handling, timings, peak memory | Executes the roadmap on one model replica; keeps one prompt's causal variants together |
| `cluster.py` | Disjoint GPU visibility, subprocess workers, global rank-to-prompt sharding, fail-fast worker supervision | Multiple RTX 6000s per node, multiple replicas, multiple nodes |
| `io.py` | JSONL journals, atomic metadata, fsync, interrupted-line repair, configuration/code/input fingerprints, strict merges | Reproducibility and restart after interruption |
| `analysis.py` | Long-form CSVs, PNG trajectories/heatmaps/ablation effects, prompt-level bootstrap intervals, matched gate DiD, external precision parity comparison | Day 7 synthesis; reports effects without treating layers as independent samples |
| `cli.py` | `generate`, `import-data`, `combine`, `sample`, `run`, `launch`, `finalize`, `analyze`, `parity` | Complete command-line workflow for Phases 1–4 |
| `scripts/00_...05_*.py` | Numbered convenience entry points accepting normal CLI options | Mirrors the plan's proposed sprint scripts |
| `scripts/launch_node.sh` | Editable GPU IDs, stage, paths, model/pass overrides, and resume; automatic single-node merge and explicit multi-node ranks | Direct cluster execution without a scheduler |
| `notebooks/analysis_figures.ipynb` | Reads merged results and calls the same analysis functions | Interactive review of generated figures and statistics |
| `tests/` | Tiny real Inkling integration tests plus data, cohort, tokenization, resume, and statistics tests | Checks mechanistic correctness without the large checkpoints or CUDA |

Paths in the table are relative to the repository root.

## Stages and outputs

Every stage writes `OUTPUT/STAGE/rank-NNNNN.jsonl`, a matching manifest, and software/hardware provenance. One JSONL row contains an entire prompt's results, so an interrupted prompt is recomputed as a unit. `finalize` validates all ranks and expected IDs before writing `merged.jsonl`.

- `screen`: native runs across T=1/2/3 (plus an optional extra count). Each score includes prediction ID/text, target probability/rank, full-vocabulary margin, entropy in nats, and Top-5. Finalization creates `cohorts.jsonl` and `cohort_report.json`.
- `coda`: visit-indexed target, draft, and bridge readouts plus native T=1/2/3 scores. Completed-pass readouts record maximum absolute logit differences and enforce parity tolerance.
- `gates`: 96 gate rows and 96 routing rows for a T=3, 12-core-layer model: two message-bearing passes × 12 layers × four channels. Additional passes increase this count accordingly.
- `means`: only invariant controls; saves CPU tensors of each `(pass, layer, channel)` final-token **gated message write**, then averages across prompts. Produces `means/control_means.pt`, with control IDs and checkpoint metadata.
- `interventions`: native baseline and each no-erase, channel ablation, message-scale condition; optionally the control-mean condition. Stores paired probability/margin changes and intervention hook counts. Scale=1 must preserve logits.
- `patches`: native T=3/T=2 baselines, self-patch checks at Passes 2/3, Pass3-bank→Pass2 tests with and without Block2, and clean/corrupted donor patches when a `pair_id` is available. `--pairs` supplies the full candidate pool, so donors need not survive filtering.
- `smoke`: rendered prompt and token IDs, pass sweep, gate/routing counts, Coda parity, ablation checks, and bank self-patch parity. Use one or two examples first.

`analyze` generates `coda_trajectories.csv/png`, `draft_bridge_by_family.png`, `hypothesis_features.csv`, `gate_dynamics.csv`, `message_routing.csv`, `forget_gate_heatmap.png`, `causal_effects.csv`, `intervention_effects.png`, `message_patches.csv`, and `statistics.json`, as applicable to the completed stages. CSVs retain family and cohort labels for more specific analyses.

Failures in model loading, hook contracts, no-CoT checks, parity, and intervention coverage stop a worker. Expected dataset exclusions (long prompts, split targets, answer-boundary merges) are recorded with reasons. They are not silently truncated or turned into wrong predictions. Special-token predictions caused by causal interventions are retained as wrong answers; native answer-boundary failures still stop the run. A run may legitimately produce too few or zero loop-required examples; inspect the cohort report and expand the pool instead of loosening criteria invisibly.

## How to interpret the hypotheses

**H1, iterative error correction.** Inspect the Pass-1 draft probability and entropy, final target flips, and forget-gate norms in `Confident-Wrong@1`. Compare no-erase recovery loss with the matched controls and with uncertain prompts. A gate spike alone is observational evidence; the no-erase intervention supplies the causal test.

**H2, staged computation.** Inspect bridge probability/rank at intermediate Coda visits. Direct-answer task variants make numeric/entity bridge probes easier to interpret than letter-choice outputs. Compare native T=2 with the Pass3-bank→Pass2 transplant, and contrast minimal-pair bank patches at Pass 2 versus Pass 3. The extra `zero_block2` condition removes an entire bank block; it does **not** isolate a particular bridge feature. Identifying specific bridge directions would require additional probes/feature interventions.

**H3, signal sharpening.** Look for correct targets already in native Pass-1 Top-5, smoothly improving margins, declining entropy, small gated-write norms, and gradual degradation across scales 1→0. The scale intervention changes the message write while preserving the forget term; it does not multiply the entire mixed activation.

The analysis module provides matched **(Pass3−Pass2) gate-change contrasts** between loop-required targets and their easy/hard controls. There are no Pass-1 message gates, so a Pass1→Pass3 gate DiD would be undefined. Bootstrap samples are matched prompt pairs, with layers/channels averaged inside each prompt. This controls family and approximate length by matching; it does not eliminate all difficulty/confidence confounding. Confidence and entropy annotations can overlap and are reported separately. Interventions should support any final causal interpretation.

The filtered cohort is selected on native T=1/T=3 behavior. Its accuracy changes are conditional on that selection, not unbiased estimates of the model's overall accuracy. Use separate candidate pools/seeds for replication and keep native transfer outcomes visible: a varloop loop-required example need not remain loop-required for the flagship.

## Architecture details that affect correctness

The gates use **tanh**, so forget/message values may be signed. Norms are nonnegative but signed means and signed contribution shares carry additional information. `g_forget=0` corresponds to keep=1. Zero-message ablation removes only `g_message * m` and retains `(1-g_forget)*x`. Mean ablation replaces the whole gated write with a mean gated write, not a mean raw bank or a mean gate.

Message retrieval uses RMS-normalized bank states, and its two source weights are reconstructed from the learned queries and checked against the actual retrieved output. The logger decomposes the mixed input into current-pass, previous Block2, and previous Block3 contributions; their signed projection shares should sum to one up to floating-point tolerance. Large positive/negative cancelling shares are possible.

Hugging Face marks block boundaries at the **first** layer of the next block. Capturing just the last layer's output loses the committed block list. Coda snapshots explicitly reconstruct both active and completed blocks, replay the **entire token sequence** through native Coda layers, then apply final block mixing, norm, LM head, and logit softcap. Decoding only the last hidden vector would lose attention/short-convolution context.

Visit indices are zero based. For T=3, the default visits are 5, 11, 17, 23, 29, 35, 41, and 47. Visits 17/29/41 are ends of core Passes 1/2/3; visit 47 is the completed native Coda state. Coda-internal visits other than the final state are rejected rather than accidentally replaying the Coda twice.

The default loader explicitly uses `attn_implementation="eager"`, `experts_implementation="eager"`, and `use_kernels=False`. Disabling Hub kernels alone does not select the reference MoE implementation: the pinned Transformers version otherwise defaults to `grouped_mm`. Backend choices are saved in worker provenance. Reference short convolutions still run through PyTorch CUDA operators; they are not forced onto CPU.

Every forward uses `use_cache=False`. No per-pass KV state is reused between prompts, pass sweeps, or interventions. `positions: final` edits only the final prompt token. `positions: all` edits all prompt positions and allows earlier-token effects to propagate naturally through that pass's attention and messages. Full-position pair patches require equal sequence lengths; token IDs are saved for reviewing their semantic alignment.

Native Coda parity is tested at pass boundaries, where a native shortened run is well defined. Prelude/mid-pass readouts are exploratory bypass probes and have no equivalent native full-pass checkpoint output. Their representational distribution can differ from normal Coda inputs.

## Candidate format and adapters

Normalized JSONL rows have this shape:

```json
{"id":"unique-id","family":"arithmetic","prompt":"Compute ... Return only the answer.\nAnswer:","answer":"7","bridge":"4","pair_id":"paired-id","metadata":{"source":"my-generator"}}
```

`bridge`, `pair_id`, and `metadata` are optional. Store raw semantic answers, without tokenizer IDs. Every worker verifies continuation tokenization in the actual assistant context. Tokenization may differ across checkpoint revisions; exclusions are auditable.

Synthetic data covers arithmetic, BFS shortest paths, uniquely solvable ordering, and contextual two-hop retrieval. Two-hop facts are invented and explicitly supplied in context. They test composition without asserting unverified world facts; MuSiQue supplies real multi-hop retrieval. Only arithmetic currently generates automatic minimal pairs, differing in one multiplier with shared choice ordering. You can attach `pair_id` to custom BFS/constraint examples using the same schema.

External adapter contracts:

| Adapter | Expected official row fields | Behavior |
| --- | --- | --- |
| `gpqa` | `Question`, `Correct Answer`, `Incorrect Answer 1/2/3` | Deterministically shuffles options and emits A–D |
| `mmlu_pro` | `question`, `options`, `answer`, `category`, optional `question_id` | Keeps math/physics/logic/computer science categories; emits source choice labels |
| `bbh` | `input`, `target` | Removes answer parentheses; use the desired logical-deduction or shuffled-object subset |
| `musique` | `question`, `answer`, `paragraphs[].paragraph_text`, optional `is_supporting`, `question_decomposition[].answer` | Supplies supporting context; takes hop-1 answer as bridge; preserves open final answers |

Use separate output files for different BBH subsets and prefix IDs if combining multiple subsets (the basic adapter uses row indices). Local records must be JSONL, one object per line. HF dataset IDs, subsets, and splits are supplied explicitly, with no remote dataset code execution. A fourth non-synthetic task family appears only after importing benchmarks; synthetic generation does not claim to replace GPQA/MMLU-Pro.

By default, final answers must be **one full token**. Set `model.require_single_token: false` only for exploratory screening: the code logs first-token metrics and teacher-forced full-target likelihood, marks these rows `first-token-only`, and excludes them from strict contrastive cohorts. Bridge probes are explicitly first-token probes and do not prove full-entity recovery.

## Precision spot-check

Create a reproducible sample from the filtered cohort, then score it with the native-precision engine available at your cluster. This repository supplies the comparison/import path; it does not assume that an installed vLLM/SGLang version exposes a particular variable-loop API.

```bash
inkling-experiment sample --input results/varloop/cohorts.jsonl --count 100 --output data/raw/parity_sample.jsonl
# Produce native_scores.jsonl with the same tokenizer, rendered prompts, pass counts, and no-CoT setting.
inkling-experiment parity --bf16 results/varloop/screen/merged.jsonl \
  --reference native_scores.jsonl --output results/varloop/precision_parity.json
```

Each native record needs `id`, optional `status: "ok"`, and `scores` with keys `"1"`, `"2"`, `"3"`. Each score needs `target_id`, `prediction`, `correct`, and `target_probability`. The comparator checks target-token agreement and reports prediction disagreements, per-pass accuracies, probability differences, and changed flip membership. Run the native engine externally using its documented loop/precision controls; no native-engine parity has been established locally.

## Provenance and scaling limits

`model.revision: main` is convenient initially; pin a model commit for the actual study. The runtime records the resolved commit, torch/Transformers/package versions, CUDA version, GPU names, device map, seed/config/input/code fingerprints, per-prompt elapsed time, and peak allocated memory per GPU. Resuming with changed code/config/input/calibration/donor files or worker topology is rejected. Rerunning with a different model or pass count requires a fresh output directory. A phase's model provenance remains alongside its merged results.

A worker owns one model replica, potentially distributed over multiple local GPUs. Data parallelism is across prompt shards, not gradients; the model is not tensor-sharded across nodes. This favors straightforward activation manipulation. Batch size is deliberately one because captures/patches need unambiguous token and pass alignment. Model loading happens once per stage per worker, not once per prompt or pass count. Coda snapshots are moved to CPU; mean calibration stores only final-token write vectors, not full activations or logits. Patch stages retain donor banks for one prompt at a time.

Runtime estimates and accuracy gains in the proposal are not reproduced results. Eager attention, sequence length, checkpoint I/O, CPU memory, PCIe bandwidth, and the number of ablation forwards will affect throughput. The worker records measurements to guide tuning.

## Validation performed and remaining cluster checks

The automated suite runs on CPU against a tiny random model using the pinned **real Inkling Transformers classes**, preserving 24 layers, the 6–17 core, three passes, attention residual blocks, convolutions, gate projections, and routing. Gate weights/queries are randomized away from zero so ablation tests cannot pass merely because initialization disables the message path. Tests check native Coda parity, signed share reconstruction, logging invariance, no-erase behavior, position scope, message/mean identity, bank identity, pass skipping, hook cleanup, Accelerate hook compatibility, target-token rules, cohort matching, journal recovery, and prompt-level statistics.

The public checkpoint tokenizer was also checked on sixteen generated examples: fifteen had valid single-token targets and one split entity was correctly excluded. The assistant text header and zero-effort rendering were verified with that tokenizer.

The full approximately 20 GB checkpoints, dequantized weight loading, CUDA/BF16 kernels, and actual multi-GPU/multi-node dispatch need the documented cluster smoke test. CPU tests do not establish empirical hypothesis support, full-checkpoint numerical parity, checkpoint memory requirements, native-precision parity, or transfer success.

## Upstream references

- [Transformers Inkling PR #51050](https://github.com/huggingface/transformers/pull/51050)
- [Pinned model implementation](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)
- [Pinned checkpoint conversion mapping](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/conversion_mapping.py)
- [Varloop checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
- [Flagship checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

These sources establish the loader/hook contract; the research claims and numerical gains remain hypotheses and reported context from the supplied plan until experiments are run.
