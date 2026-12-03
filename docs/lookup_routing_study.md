# Crossed-donor lookup study

This is a new experiment, separate from `results/varloop-d6-gpu0-3`. It asks
whether retrieved cross-pass messages redirect a recipient's lookup through a
donor's intermediate entity, rather than copying the donor's answer or label.
The job is staged for manual launch. No agent starts GPU inference.

## Launch on d6

Use your normal tmux server. The node currently exposes seven healthy 48 GB
A6000s, GPU indices 0–6. The frozen plan assigns three replicas to **(0,1)**,
**(2,3)** and **(4,5,6)**. The third replica uses all three remaining GPUs for
layer placement; a single 48 GB GPU cannot hold the BF16 checkpoint. This uses
every allocated GPU without changing precision. It is Accelerate layer dispatch,
not tensor parallelism, and does not guarantee simultaneous 100% GPU utilization.
GPU 7 is not exposed and is not selected. A busy or missing planned GPU stops
launch rather than being silently shared or replaced.

Inside your manually created tmux session:

```bash
cd ~/LoopedTransformerInterp
git pull --ff-only
nvidia-smi
GPU_IDS=auto bash scripts/launch_lookup.sh
```

Explicit `GPU_IDS=auto` overrides the old `GPU_IDS=0,1` or `0,1,2,3` shell
setting. The staged `results/lookup-routing-v1/node_plan.json` fixes the actual
GPU UUIDs and layout. Subsequent stages/resume keep that layout. Override
`CPU_THREADS` to change the per-worker CPU setting before creating a new plan;
the default is 8 per replica. The job does not modify unrelated tmux sessions.

If you need a session first, run `tmux new -s lookup-routing` from the d6 SSH
shell. Detach with Ctrl-b then d; reattach on d6 with
`tmux attach -t lookup-routing`.

The main command performs CPU preflight, per-replica hook smoke checks, pilot,
pilot quality gating, selected main-data generation/token audit, main study,
strict merge, and analysis. It resumes identical journals automatically. A lock
prevents two pipelines from writing the same output. Changing inputs, source,
config, software versions, worker topology, or GPU identities requires fresh
data/output directories. Keep the source checkout unchanged during a run.

## Data and predeclared pilot gate

Each problem family contains a recipient, a relevant donor and an independently
generated unrelated control with the same task structure. Recipient and relevant
donor differ at exactly two rule destinations. Executable graph traversal
checks all answers and the recipient's counterfactual answer before any model
execution. The recipient's correct answer, counterfactual answer and donor answer
are three distinct entities, all among four choices. Entity names are E–Z;
response labels are A–D, so an entity symbol is never a valid response label.

Example: the recipient follows A→B→C, but its rules also contain X→D. The donor
follows A→X→E. A bridge-directed transplant would make the recipient answer D;
donor-answer copying would give E; an unaffected recipient would retain C.
Actual data uses separately randomized entity names and shuffled rule orders.

The pilot contains **32 independent families**, four label permutations and two
response prefixes: **256 cases**. There are four difficulty arms: 2 or 3 hops,
each with 4 or 12 distractor rules; eight families per arm. Every role's correct
label cycles through all four labels within its family. Donor and recipient
choice orders differ. Label collisions are retained and explicitly analyzed.

The two prefixes are `Answer:` and `The answer is`, appended after the verified
assistant text header, with a single space in the scored continuation. The
actual checkpoint tokenizer must verify every A/B/C/D continuation as one
distinct token and locate the query-subject anchor unambiguously. No entity is
dropped for tokenizer convenience. A failed audit stops the job.

For each pilot role, native T1/T2/T3 predictions are saved. Representative
recipient/donor continuations of up to eight tokens are selected by fixed IDs,
not success, and stored for inspection. Primary scoring is unrestricted
full-vocabulary top-1; choice-conditioned scores are diagnostic secondary
metrics, never a replacement for format compliance.

An arm/prefix must meet all predeclared criteria:

- Recipient/donor T3 response-label compliance ≥98%.
- Both recipient and donor correct at T3 in ≥50% of cases.
- Recipient T3 accuracy ≥75%.
- Recipient T3 minus T1 accuracy ≥5 percentage points.

Among passing arms, selection maximizes the pilot T3–T1 gain, then pair accuracy,
then compliance, with fixed prefix/distractor tie breaks. No transplant outcomes
are measured or used for selection. If no arm passes, `pilot_report.json` records
`blocked_pilot_quality` and the main study is **not launched**. Review the pilot
samples and design before making an explicit new configuration/run; thresholds
are never relaxed automatically.

The main pool is **200 new independent families**: 100 each from seeds 271828
and 314159, disjoint from pilot seed 161803. Four permutations give **800 cases**.
Only the pilot-selected arm/prefix is used. All main prompts undergo the same
token audit before main weights are loaded.

## Interventions and controls

The model/checkpoint, BF16 conversion and reference backends match the prior
study. TF32 matmul is disabled. Native recipient T1/T2/T3 and donor/unrelated
T3 predictions are recorded. The retrieved message `m` is captured at the input
to each native message gate on passes 2/3, for the query-subject and final
prompt token positions. The gate then recomputes its normal keep/gain mix using
the recipient state and substituted message. We do not replace gate parameters,
whole hidden states or entire memory banks.

Conditions cross:

- Recipient/donor pass: **2 or 3**, with the recipient still run to T3.
- Recipient/source anchor: **query subject or final prompt position**, aligned
  by explicit token offsets within each role rather than assumed sequence lengths.
- Channels: **Q, K, V, MLP individually**, plus secondary joint QK.
- Intervention: relevant donor, unrelated donor, or random control.

Random replacement is clean-recipient message plus isotropic noise whose norm
equals donor-minus-clean-recipient at that site. This matches edit norm relative
to the **clean reference**, not necessarily the live message after preceding
interventions. Native gate normalization remains active. RNG seeds are saved.
Self patches at both passes/anchors edit all four channels and must preserve
logits within 1e-4. Each replica runs these checks before its pilot/main work;
each main case repeats them. Expected hook coverage is enforced.

There are **60 relevant/unrelated/random conditions + 4 self checks per case**.
Together with five native forwards this is **55,200 main forwards** across three
replicas, before pilot/smoke work. The rank logs record measured case times;
use pilot timings as a rough guide, recognizing the main case executes many more
forwards. This is a substantial follow-up, not a two-minute diagnostic.

All token-valid cases are run. Primary reporting is restricted, as declared in
advance, to recipient and donor both correct in their unedited T3 runs. Secondary
reports cover all valid cases, that primary group without donor-label collisions,
and native wrong-at-T1/correct-at-T3 cases. Never select on transplant success.

## Evaluation and outputs

Outcomes distinguish original recipient answer, recipient counterfactual answer,
donor semantic answer, other choice and invalid response format. Donor-label
copying is measured separately. The primary comparisons are paired differences
in counterfactual-answer rate: relevant donor minus random and unrelated controls.
There is no post-intervention format filtering. This is an offline content
intervention using a separately computed donor, not an inference-speed claim.

All estimates weight independent families equally, averaging eligible label
permutations inside a family. Percentile intervals use 2,000 family bootstrap
resamples, seed 42. They are exploratory and unadjusted for multiple comparisons.
The main seeds are also reported separately. Empty eligible groups are explicit,
not treated as zero-success evidence. This design avoids dependence on finding
rare easy/hard cohorts, but does not retroactively fix the old control matching.

| Path relative to repository | Contents |
| --- | --- |
| `configs/lookup_routing.yaml` | Frozen design defaults and quality thresholds |
| `data/lookup-routing-v1/pilot.jsonl` | Recipient/donor/unrelated prompts and executable answers |
| `data/lookup-routing-v1/main.jsonl` | Held-out selected-arm cases, generated after pilot passes |
| `results/lookup-routing-v1/frozen_config.json` | Exact run configuration |
| `results/lookup-routing-v1/node_plan.json` | GPU indices/UUIDs, unequal groups and CPU threads |
| `results/lookup-routing-v1/preparation.json` | CPU preparation and tokenizer audit |
| `results/lookup-routing-v1/pilot_report.json`, `selection.json` | Pilot measurements, quality decision and frozen selection |
| `results/lookup-routing-v1/{pilot,main}/` | Journals, strict manifests, native/intervention records, provenance and hook-smoke results |
| `results/lookup-routing-v1/logs/` | Per-stage/rank worker logs |
| `logs/lookup-*.log` | Overall pipeline log |
| `results/lookup-routing-v1/pipeline_status.json` | Current phase, quality block or completion |
| `results/lookup-routing-v1/analysis/` | Statistics including per-seed results, outcome/contrast CSVs and routing-versus-copying figure |

Read-only preparation commands (no model inference):

```bash
source scripts/runtime_env.sh
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m inkling_interp.lookup_cli prepare
.venv/bin/python -m inkling_interp.lookup_cli plan --gpu-ids auto
DRY_RUN=1 GPU_IDS=auto bash scripts/launch_lookup.sh
```

Tests cover graph ground truth, label balance and seed separation; actual tiny
Inkling message hooks, self identity and random reference norms; held-out pilot
gating; family-level uncertainty; heterogeneous GPU visibility; frozen artifacts
and worker resume; and report generation. The actual checkpoint tokenizer is
audited on CPU. Full-model pilot compliance and multi-GPU hook parity are checked
when the user launches; staging and CPU tests do not establish those results.
