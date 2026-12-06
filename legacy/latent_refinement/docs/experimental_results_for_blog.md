# What looping changes in Inkling: experimental results for a blog post

**Results snapshot: December 4, 2026, Pacific time.** This document covers both completed research runs. It separates measured results, interpretations, and claims that remain unsupported. The companion [full statistical tables](experimental_results_full_tables.md) preserve every saved intervention subgroup and every lookup outcome/control estimate; this document presents the complete experiment inventory and the tables most useful for writing.

**The central finding:** on a new, held-out synthetic lookup set, accuracy rises from **70.12% with one pass to 95.25% with three passes**. In the earlier selected cohort, disabling message writes or changing the keep/forget computation often damages recovered answers. However, the controlled donor study does **not** show reliable donor-specific redirection above both controls. These are different claims and should stay separate in the post.

## Contents

1. [Claim map and shared setup](#1-claim-map-and-shared-setup)
2. [Original screening: what improved, and what was confounded](#2-original-screening-what-improved-and-what-was-confounded)
3. [Cohorts and incomplete control matching](#3-cohorts-and-incomplete-control-matching)
4. [Coda readouts: answer, draft, and bridge trajectories](#4-coda-readouts-answer-draft-and-bridge-trajectories)
5. [Gate dynamics and source routing](#5-gate-dynamics-and-source-routing)
6. [Causal message and forgetting interventions](#6-causal-message-and-forgetting-interventions)
7. [Bank transplants and original minimal-pair patches](#7-bank-transplants-and-original-minimal-pair-patches)
8. [Follow-up design and pilot selection](#8-follow-up-design-and-pilot-selection)
9. [Held-out lookup accuracy and replication](#9-held-out-lookup-accuracy-and-replication)
10. [All donor-transplant conditions](#10-all-donor-transplant-conditions)
11. [Secondary populations and seed consistency](#11-secondary-populations-and-seed-consistency)
12. [Integrity checks and scope limits](#12-integrity-checks-and-scope-limits)
13. [Suggested blog structure and wording](#13-suggested-blog-structure-and-wording)
14. [Artifact index and statistical conventions](#14-artifact-index-and-statistical-conventions)

## 1. Claim map and shared setup

| Potential blog claim | Evidence available | Assessment |
| --- | --- | --- |
| Additional loop passes improve lookup accuracy | 800 held-out cases / 200 families; two independent main seeds | Supported for the selected synthetic lookup distribution |
| Message pathways affect recovered answers | Deterministic message-write ablations on 299 selected loop-required prompts | Supported within that selected cohort and intervention scope |
| The native keep/forget mix matters | No-erase interventions; largest damage when both later passes are edited | Supported conditionally; does not identify an erased error representation |
| The model carries a portable intermediate lookup entity in these messages | Crossed-donor tests with semantic, random, and unrelated controls | Not established: no primary condition clearly beats both controls |
| Looping is only confidence sharpening | Top-5/margin trajectories plus causal effects | Too strong; observations are compatible with several mechanisms |
| One mechanism explains all tasks or all Inkling checkpoints | One research checkpoint, synthetic data, restricted interventions | Not tested |
| Later-pass banks can provide an inference speedup | Offline T3-bank→T2 transplant requires separately computing a T3 donor | Not an efficiency result |

| Shared setting | Actual configuration |
| --- | --- |
| Checkpoint | thinkingmachines/TML-d24-varloop-research |
| Requested checkpoint revision | 91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d |
| Precision | BF16 with model-designated FP32 modules; checkpoint conversion to floating-point weights |
| Software recorded on d6 | Python 3.12.3; PyTorch 2.14.1+cu126; Transformers 5.24.0; Accelerate 1.16.0; safetensors 0.8.0 |
| Execution | Two model replicas, GPU groups (0,1) and (2,3), RTX A6000 48 GB; Accelerate layer dispatch |
| Forward path | Eager attention and experts; Hub kernel replacements disabled; use_cache=False |
| Response evaluation | Immediate next-token, unrestricted full-vocabulary top-1; no generated chain-of-thought is used to solve/evaluate primary cases |
| Pass notation | T1/T2/T3 = one/two/three native middle-block passes |
| Core and sites | Core layers 6–17; Q/K/V/MLP message channels; original interventions at final prompt token |
| Interpretive boundary | Requesting zero reasoning effort does not make every original prompt obey the requested answer format; the follow-up explicitly audits compliance |

| Run | Data and completed experiments | Status |
| --- | --- | --- |
| Original: varloop-d6-gpu0-3 | 4,000 candidates; screening; 717-prompt Coda, gate/routing, intervention and bank-patch stages; 123-control mean calibration | Completed December 3 |
| Follow-up: lookup-routing-v1 | 256-case pilot; 800-case held-out main; 64 intervention/control conditions per case; two independent main seeds | Completed December 4 at 04:42 Pacific; exit status 0 |

## 2. Original screening: what improved, and what was confounded

**Question.** Does more loop compute improve immediate-answer accuracy across several synthetic tasks?

**Data and method.** The generator produced 500 cases in each of four task families × two answer formats: nested arithmetic, directed shortest-path length (BFS), unique four-item ordering (deduction), and invented-context two-hop retrieval (multihop). Choice prompts request A–D; direct prompts request the answer itself. Of 4,000 candidates, 365 direct-multihop answers were excluded because their target continuation required two tokens. Every retained case was scored at T1/T2/T3 using full-vocabulary top-1, without restricting outputs to the options.

**Evaluation.** The denominator below is retained, token-valid cases, before cohort selection. Values are exact correct counts and accuracies. These are task-and-format outcomes, not external benchmark scores.

| Task | Format | Candidates | Retained | T1 correct | T2 correct | T3 correct | T3−T1, pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arithmetic | choice | 500 | 500 | 122/500 (24.40%) | 132/500 (26.40%) | 131/500 (26.20%) | +1.80 |
| arithmetic | direct | 500 | 500 | 4/500 (0.80%) | 1/500 (0.20%) | 2/500 (0.40%) | -0.40 |
| bfs | choice | 500 | 500 | 7/500 (1.40%) | 131/500 (26.20%) | 166/500 (33.20%) | +31.80 |
| bfs | direct | 500 | 500 | 0/500 (0.00%) | 0/500 (0.00%) | 0/500 (0.00%) | +0.00 |
| deduction | choice | 500 | 500 | 135/500 (27.00%) | 332/500 (66.40%) | 345/500 (69.00%) | +42.00 |
| deduction | direct | 500 | 500 | 110/500 (22.00%) | 130/500 (26.00%) | 195/500 (39.00%) | +17.00 |
| multihop | choice | 500 | 500 | 440/500 (88.00%) | 500/500 (100.00%) | 500/500 (100.00%) | +12.00 |
| multihop | direct | 500 | 135 | 135/135 (100.00%) | 135/135 (100.00%) | 135/135 (100.00%) | +0.00 |
| All retained | mixed | 4000 | 3635 | 953/3635 (26.22%) | 1361/3635 (37.44%) | 1474/3635 (40.55%) | +14.33 |

| Issue found in the original run | Measured evidence | Implication for the post |
| --- | --- | --- |
| Direct BFS answer-format failure | All 500 T3 predictions begin with 'We'; 0/500 exact first-token answers | Cannot equate these wrong first tokens with inability to solve shortest paths |
| Direct arithmetic answer-format failure | 439/500 T3 predictions begin with '('; only 2/500 score correct | Arithmetic direct-answer accuracy is heavily confounded by response style |
| Direct multihop token filter | 365/500 excluded; all 135 retained answers are 'Mika' | 100% accuracy in this retained stratum is not diverse two-hop generalization |
| Choice response style also matters | Some choice predictions are unrestricted non-label tokens, e.g. 'We' | Retain the full-vocabulary metric; do not silently replace it with best-of-four scoring |
| Overall aggregate mixes these strata | 3,635 token-valid cases with unequal retained counts | Use family/format tables; avoid the mixed total as the headline finding |

**Blog interpretation.** The original screen found substantial improvements in choice BFS, ordering, and contextual retrieval, but exposed response-format and token-selection confounds. The follow-up was designed to address those confounds prospectively. It does not retroactively repair the original data.

## 3. Cohorts and incomplete control matching

**Question.** Which prompts change behavior with more passes, and do easy/hard controls provide a fair comparison for their internal dynamics?

**Method.** A loop-required target must be wrong at T1 with margin ≤−0.5 and correct at T3 with margin ≥0.5. Loop-invariant controls are correct at all three passes with T1 margin ≥1.0. Always-fail controls are wrong at all three passes. Loop-degraded prompts are correct at T1 and wrong at T3. Other patterns remain unassigned. Margin is target logit minus the strongest competing logit.

Targets were matched independently to easy and hard controls from the same task family and answer format within ±64 prompt tokens, without replacement. All selected targets and the available matched controls proceeded to mechanistic analysis; analysis was not restricted to complete matched triples.

| Cohort | Available after screening | Selected for mechanisms | Arithmetic | BFS | Deduction | Multihop |
| --- | --- | --- | --- | --- | --- | --- |
| Loop-Required | 299 | 299 | 4 | 100 | 170 | 25 |
| Loop-Invariant | 587 | 123 | 4 | 1 | 93 | 25 |
| Always-Fail | 2066 | 263 | 4 | 100 | 159 | 0 |
| Loop-Degraded | 32 | 32 | 18 | 1 | 13 | 0 |
| Unassigned | 651 | 0 | — | — | — | — |

| Matching quantity | Result | What it means |
| --- | --- | --- |
| Loop-required targets | 299 | All selected targets are retained |
| Targets with an invariant control | 123/299 (41.14%) | 176 targets lack this control |
| Targets with an always-fail control | 263/299 (87.96%) | 36 targets lack this control |
| Targets with both controls | 98/299 (32.78%) | Complete triples cover only a minority of targets |
| Complete triples by task | BFS 1; deduction 93; arithmetic 4; multihop 0 | Complete-case results would mostly describe deduction |
| Post-hoc maximum matching capacity | Invariant 123; always-fail 263 | A maximum-cardinality audit found the same counts; changing greedy order alone does not fix coverage |

| Task/format | Loop-required available | Invariant available | Always-fail available |
| --- | --- | --- | --- |
| arithmetic/choice | 4 | 25 | 346 |
| arithmetic/direct | 0 | 0 | 495 |
| bfs/choice | 100 | 1 | 311 |
| bfs/direct | 0 | 0 | 500 |
| deduction/choice | 131 | 54 | 120 |
| deduction/direct | 39 | 55 | 294 |
| multihop/choice | 25 | 317 | 0 |
| multihop/direct | 0 | 135 | 0 |

**Why matching is incomplete.** Control supply is task-specific. Choice BFS has 100 loop-required targets but only one invariant example. Choice multihop has 25 targets and no always-fail examples. Large pools in another task or answer format cannot be substituted while preserving the matching rules. For easy controls, the audit finds no target completely devoid of an individual candidate, but candidates are shared and cannot be reused. For hard controls, 25 targets have no candidate at all; additional losses arise from scarcity/length constraints.

**How to address it.** A future original-design replication should use a larger, independently sampled pool with targeted task/difficulty strata, prospectively track feasible control supply, and report complete-pair/triple sensitivity analyses without weakening the matching rule after seeing effects. The new donor study avoids requiring rare easy/hard cohorts: every family has structurally specified recipient, donor and unrelated prompts. It answers a related content-causality question rather than completing the old matches.

| Loop-required signature | Result | Interpretation |
| --- | --- | --- |
| Recovered by T2 | 233/299 (77.93%) | Most selected recoveries occur before the final pass |
| Still wrong at T2, correct at T3 | 66/299 (22.07%) | A substantial subset depends on the third native pass |
| Confident-wrong at T1: top-token probability ≥0.5 | 163/299 (54.52%) | Not all recoveries start from diffuse distributions |
| T1 entropy ≥3 nats | 0/299 | The predeclared high-entropy loop-required subgroup is absent |
| Correct target already in T1 Top-5 | 260/299 (86.96%) | Compatible with sharpening among existing candidates |
| Nondecreasing native T1/T2/T3 margin | 246/299 (82.27%) | Compatible with gradual refinement; not proof of one mechanism |

## 4. Coda readouts: answer, draft, and bridge trajectories

**Question.** As the recurrent core runs, does the model suppress its initial answer, strengthen the correct answer, or surface an intermediate entity?

**Data and method.** All 717 selected prompts were evaluated with full-sequence Coda replay at eight zero-based visits. The lens reuses the native Coda, normalization, final block mix, LM head and logit softcap. The draft token is the native T1 top prediction. The bridge is a task-provided intermediate token where available; deduction has no bridge annotation.

**Evaluation.** The following table averages token probabilities over the 299 loop-required prompts. Bridge means use only prompts carrying a bridge (129 prompts: arithmetic, BFS, multihop). Visits 17/29/41 correspond to completed core passes and reproduce native T1/T2/T3. Visit 47 is the final native Coda state. The other visits are exploratory bypass readouts and need not form a smooth trajectory.

| Visit | Site | Correct-answer P | T1-draft P | Bridge-token P | Bridge n |
| --- | --- | --- | --- | --- | --- |
| 5 | Prelude end | 1.36% | 0.84% | 0.40% | 129 |
| 11 | Core pass 1 midpoint | 0.94% | 37.81% | 0.19% | 129 |
| 17 | Core pass 1 end / native T1 | 12.25% | 52.17% | 3.03% | 129 |
| 23 | Core pass 2 midpoint | 2.08% | 34.74% | 0.45% | 129 |
| 29 | Core pass 2 end / native T2 | 52.75% | 16.96% | 8.99% | 129 |
| 35 | Core pass 3 midpoint | 3.93% | 37.31% | 0.48% | 129 |
| 41 | Core pass 3 end / native T3 | 66.60% | 9.46% | 9.82% | 129 |
| 47 | Final native Coda | 66.60% | 9.46% | 9.82% | 129 |

| Cohort | n | T1 target P | T2 target P | T3 target P | T1 entropy | T2 entropy | T3 entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Loop-Required | 299 | 12.25% | 52.75% | 66.60% | 1.594 | 1.190 | 1.049 |
| Loop-Invariant | 123 | 69.86% | 91.42% | 91.02% | 1.158 | 0.377 | 0.374 |
| Always-Fail | 263 | 5.63% | 11.53% | 13.39% | 1.600 | 1.385 | 1.460 |
| Loop-Degraded | 32 | 30.81% | 32.41% | 28.19% | 2.096 | 1.476 | 1.435 |

**Blog interpretation.** On selected recovered cases, the correct token strengthens while the initial wrong token weakens at completed-pass boundaries. Bridge-token probability also rises on average. This is an observational readout: a bridge's first token becoming more decodable does not demonstrate that the model computes or uses the full intermediate entity. The selection rule guarantees T1 failure/T3 success in the target cohort, so its recovery trajectory is not an unbiased population effect.

The companion tables include all visits for every cohort and every task/cohort combination.

## 5. Gate dynamics and source routing

**Question.** Do later passes alter the balance between the current state and retrieved messages, and is that change special to loop-required prompts?

**Method.** On each of 717 prompts, record 96 gate sites and 96 routing sites: two message-bearing passes × 12 core layers × four channels. Gates use signed tanh outputs. The mixed input has a current-state term `(1 − g_forget) × x` and a message-write term `g_message × m`. Forget-gate L2 is a norm, not a percentage erased. The source routing weights beta₂/beta₃ describe retrieval from the previous pass's two bank blocks; they differ from the signed contribution shares after mixing.

**Evaluation.** Below are descriptive means across the 12 layers and four channels within each prompt, then across prompts. They do not treat individual layers as independent observations.

| Cohort | n | Pass | Forget L2 | Message gate L2 | Gated-write L2 |
| --- | --- | --- | --- | --- | --- |
| Loop-Required | 299 | 2 | 36.5628 | 24.6485 | 24.8178 |
| Loop-Required | 299 | 3 | 36.4045 | 27.2793 | 26.7519 |
| Loop-Invariant | 123 | 2 | 36.5561 | 24.1433 | 24.4714 |
| Loop-Invariant | 123 | 3 | 35.5566 | 28.1008 | 27.1049 |
| Always-Fail | 263 | 2 | 36.5148 | 24.7377 | 24.8804 |
| Always-Fail | 263 | 3 | 36.5532 | 27.0509 | 26.6053 |
| Loop-Degraded | 32 | 2 | 36.4189 | 24.4001 | 24.8575 |
| Loop-Degraded | 32 | 3 | 36.1062 | 27.8705 | 27.2111 |

| Cohort | Pass | beta₃ | Current share | Block2 share | Block3 share |
| --- | --- | --- | --- | --- | --- |
| Loop-Required | 2 | 0.7121 | 0.7885 | 0.0600 | 0.1515 |
| Loop-Required | 3 | 0.6939 | 0.7531 | 0.0765 | 0.1703 |
| Loop-Invariant | 2 | 0.6961 | 0.7926 | 0.0632 | 0.1442 |
| Loop-Invariant | 3 | 0.6681 | 0.7409 | 0.0874 | 0.1717 |
| Always-Fail | 2 | 0.7201 | 0.7879 | 0.0582 | 0.1539 |
| Always-Fail | 3 | 0.7019 | 0.7565 | 0.0731 | 0.1704 |
| Loop-Degraded | 2 | 0.7203 | 0.7881 | 0.0587 | 0.1531 |
| Loop-Degraded | 3 | 0.6924 | 0.7434 | 0.0798 | 0.1768 |

The matched gate contrast is **(target Pass3−Pass2 forget L2) − (control Pass3−Pass2 forget L2)**, averaging sites within prompts. It is an observational difference in changes, not a randomized causal effect. Intervals below are saved 95% matched-prompt-pair bootstrap intervals in raw norm units.

| Control | Target subgroup | Matched pairs | Gate-change contrast [95% CI] |
| --- | --- | --- | --- |
| Always-Fail | all | 263 | -0.1255 [-0.1902, -0.0639] |
| Always-Fail | Confident-Wrong@1 | 140 | -0.0256 [-0.0739, 0.0214] |
| Always-Fail | Uncertain@1 | 0 | — (empty group) |
| Always-Fail | Flip@2 | 197 | -0.0894 [-0.1460, -0.0366] |
| Always-Fail | Flip@3 | 66 | -0.2332 [-0.4272, -0.0564] |
| Loop-Invariant | all | 123 | 0.0882 [-0.0396, 0.2131] |
| Loop-Invariant | Confident-Wrong@1 | 47 | 0.0393 [-0.1304, 0.2079] |
| Loop-Invariant | Uncertain@1 | 0 | — (empty group) |
| Loop-Invariant | Flip@2 | 85 | 0.0582 [-0.0619, 0.1702] |
| Loop-Invariant | Flip@3 | 38 | 0.1555 [-0.1829, 0.4885] |

**Blog interpretation.** There is no clear all-target difference from invariant controls: its interval crosses zero. The contrast against always-fail controls is negative, showing task/control-dependent dynamics rather than a universal positive forgetting spike. Gate summaries alone cannot establish error correction; use the interventions below for causal evidence. The supplement includes channel-specific dynamics and routing tables.

## 6. Causal message and forgetting interventions

**Question.** Are later message writes and the native keep/forget mix necessary for the answers that additional passes recover?

**Data and method.** Every selected prompt received a native T3 baseline and 12 deterministic intervention conditions. All edits are at the final prompt position across core layers 6–17. Except for pass-specific no-erase conditions, edits affect passes 2 and 3. No-erase sets the forget term to zero (keep=1) while retaining the message write. Channel ablation removes only that channel's gated message write. Message scaling multiplies the gated write, not the whole mixed activation. Mean replacement substitutes the gated write averaged over the 123 selected invariant controls, separately by pass/layer/channel.

**Evaluation.** Tables report paired accuracy change in percentage points relative to each prompt's unedited T3 result. Brackets are the original saved 95% prompt-bootstrap intervals, unadjusted for multiple comparisons. Prompts include related synthetic variants, so this bootstrap does not fully account for their shared generation structure. The selected loop-required and invariant baselines are 100% correct by definition; always-fail and loop-degraded T3 baselines are 0%.

| Condition | Exact intervention | Loop-required n=299 | Invariant n=123 | Always-fail n=263 | Degraded n=32 |
| --- | --- | --- | --- | --- | --- |
| no_erase_p2 | Keep=1 at pass 2; retain writes | -1.00 [-2.34, 0.00] | 0.00 [0.00, 0.00] | 3.80 [1.52, 6.46] | 28.12 [12.50, 43.75] |
| no_erase_p3 | Keep=1 at pass 3; retain writes | -13.71 [-17.73, -10.03] | -0.81 [-2.44, 0.00] | 9.13 [5.70, 12.55] | 15.62 [3.12, 28.12] |
| no_erase_all | Keep=1 at passes 2 and 3; retain writes | -24.75 [-29.43, -20.07] | 0.00 [0.00, 0.00] | 2.66 [0.76, 4.56] | 56.25 [37.50, 71.88] |
| ablate_qk | Remove Q and K gated writes | -23.75 [-28.76, -19.06] | 0.00 [0.00, 0.00] | 3.80 [1.52, 6.46] | 46.88 [31.25, 65.62] |
| ablate_v | Remove V gated writes | -3.01 [-5.02, -1.34] | -0.81 [-2.44, 0.00] | 1.52 [0.38, 3.04] | 15.62 [3.12, 28.12] |
| ablate_mlp | Remove MLP gated writes | -21.07 [-25.75, -16.72] | -3.25 [-6.50, -0.81] | 5.32 [2.66, 8.37] | 15.62 [3.12, 31.25] |
| message_scale_0 | All gated writes ×0 | -14.05 [-17.73, -10.37] | -1.63 [-4.07, 0.00] | 12.17 [8.37, 16.35] | 31.25 [15.62, 46.88] |
| message_scale_0.25 | All gated writes ×0.25 | -7.36 [-10.37, -4.68] | -0.81 [-2.44, 0.00] | 11.41 [7.98, 15.21] | 21.88 [9.38, 37.50] |
| message_scale_0.5 | All gated writes ×0.5 | -4.68 [-7.36, -2.67] | -0.81 [-2.44, 0.00] | 3.80 [1.52, 6.08] | 28.12 [12.50, 43.75] |
| message_scale_0.75 | All gated writes ×0.75 | -2.34 [-4.02, -0.67] | 0.00 [0.00, 0.00] | 3.04 [1.14, 5.32] | 21.88 [9.38, 37.50] |
| message_scale_1 | All gated writes ×1 (identity) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mean_message | Replace gated writes with invariant-control means | -6.02 [-8.70, -3.34] | -0.81 [-2.44, 0.00] | 27.38 [22.05, 33.08] | 21.88 [9.38, 37.50] |

**Blog interpretation.** In this selected cohort, preserving the native keep/forget mix and message writes matters. Removing QK or MLP writes lowers recovered-answer accuracy by about 24 or 21 points; removing V writes has a smaller effect. Reducing all message writes gives a graded decline. These interventions can also rescue some always-fail and loop-degraded cases, so the native message pathway is not uniformly beneficial.

The smaller loss from removing all writes than from some individual channel ablations illustrates nonlinear interactions; do not add channel effects or infer a simple independent allocation of reasoning across channels. Likewise, a no-erase effect demonstrates dependence on the native mix, not that the removed content is specifically an incorrect draft.

**Matched sensitivity analysis.** To avoid comparing the entire unmatched target pool to a different task mixture, the post-hoc audit also computed paired target-minus-control accuracy effects on the available matches. These intervals resample matched prompt pairs (2,000 resamples, seed 42); they remain conditional and exploratory.

| Control | Intervention | Pairs | Target Δacc, pp | Control Δacc, pp | Difference, pp [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Loop-Invariant | no_erase_all | 123 | -13.82 | +0.00 | -13.82 [-20.33, -8.13] |
| Loop-Invariant | ablate_qk | 123 | -21.95 | +0.00 | -21.95 [-29.27, -14.63] |
| Loop-Invariant | ablate_mlp | 123 | -30.08 | -3.25 | -26.83 [-35.77, -17.89] |
| Loop-Invariant | ablate_v | 123 | -1.63 | -0.81 | -0.81 [-4.07, 1.63] |
| Always-Fail | no_erase_all | 263 | -27.00 | +2.66 | -29.66 [-35.37, -23.95] |
| Always-Fail | ablate_qk | 263 | -25.48 | +3.80 | -29.28 [-35.74, -23.57] |
| Always-Fail | ablate_mlp | 263 | -22.81 | +5.32 | -28.14 [-34.22, -22.81] |
| Always-Fail | ablate_v | 263 | -3.42 | +1.52 | -4.94 [-7.60, -2.66] |

These matched results preserve damage to target performance for QK, MLP and no-erase interventions relative to easy controls. The V contrast against easy controls remains inconclusive. Mean calibration reuses the same invariant controls used for evaluation; its control behavior is not an independent held-out calibration test. Full probability/margin effects, annotation strata, and all task/cohort effects appear in the companion tables.

## 7. Bank transplants and original minimal-pair patches

### 7.1 Can a later bank change a shorter recipient run?

**Method.** Capture a prompt's bank at pass 3, then transplant it into the same prompt's pass-2 message bank while running the recipient for only two passes. A second condition additionally zeros bank Block2. These are whole-bank edits at the final token and differ from the follow-up's raw Q/K/V/MLP message substitutions. The two self-bank conditions are identity checks against native T3.

**Evaluation.** Exact correct counts and accuracies are shown on all 717 selected prompts, split by their original cohort.

| Cohort | n | Native T2 | Native T3 | Self bank P2 | Self bank P3 | T3 bank→T2 | T3 bank→T2, zero Block2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Loop-Required | 299 | 233/299 (77.93%) | 299/299 (100.00%) | 299/299 (100.00%) | 299/299 (100.00%) | 258/299 (86.29%) | 235/299 (78.60%) |
| Loop-Invariant | 123 | 123/123 (100.00%) | 123/123 (100.00%) | 123/123 (100.00%) | 123/123 (100.00%) | 123/123 (100.00%) | 123/123 (100.00%) |
| Always-Fail | 263 | 0/263 (0.00%) | 0/263 (0.00%) | 0/263 (0.00%) | 0/263 (0.00%) | 16/263 (6.08%) | 48/263 (18.25%) |
| Loop-Degraded | 32 | 11/32 (34.38%) | 0/32 (0.00%) | 0/32 (0.00%) | 0/32 (0.00%) | 17/32 (53.12%) | 15/32 (46.88%) |

On loop-required prompts, the later bank raises the shorter run from **233/299 (77.93%)** to **258/299 (86.29%)**, a paired gain of **8.36 [4.01, 12.71] percentage points** (descriptive reanalysis using a prompt bootstrap, 2,000 resamples, seed 42). It still falls short of native T3. Zeroing Block2 reduces the patched accuracy to 235/299.

**Blog interpretation.** A later bank can causally alter and sometimes improve a shorter run. This does not isolate a specific bridge representation, and computing the pass-3 donor first precludes an inference-speedup claim.

### 7.2 Original arithmetic donor pairs

**Data and method.** Only arithmetic supplies automatic minimal pairs in the original generator: one multiplier changes while option ordering is shared. Thirty selected recipients have available pairs: four loop-required, four invariant, four always-fail, and 18 loop-degraded. Donors need not be correct and need not survive cohort selection. Only **one of the 30 donor native answers is correct**. This is a major limit on interpreting donor-answer transfer.

| Condition | Recipient pairs | Recipient answer correct | Predicts donor target token | Mean donor-target P |
| --- | --- | --- | --- | --- |
| pair_bank_p2 | 30 | 9/30 (30.00%) | 1/30 (3.33%) | 4.71% |
| pair_bank_p3 | 30 | 11/30 (36.67%) | 1/30 (3.33%) | 4.45% |

These arithmetic patches do not establish a portable intermediate computation or answer-copying mechanism. Shared option ordering also fails to separate semantic answer transfer from label copying as cleanly as the new study. The supplement breaks this small sample down by cohort.

## 8. Follow-up design and pilot selection

**Question.** Can a donor message redirect a recipient through a donor's intermediate entity, while the recipient uses its own rules to finish the lookup?

**Constructed counterfactual.** For illustration only: a recipient follows A→B→C and also contains X→D; a donor follows A→X→E. A successful intermediate redirect yields D, donor-answer copying yields E, and unchanged behavior yields C. Actual data uses randomized E–Z entity names, reserving A–D for response labels. Recipient and relevant donor share rule keys/order and differ at exactly two rule destinations. All three semantic outcomes are distinct and included among four choices.

Each independent graph family has recipient, relevant donor, and independently generated unrelated-control prompts, plus four label permutations. Each role's correct label cycles through A–D. Donor and recipient option orders differ. All contextual answer-label tokens and query positions are audited using the real tokenizer; no entity is dropped for tokenizer convenience.

**Pilot data.** 32 independent families, four label permutations and two response prefixes = 256 cases. Four difficulty arms cross two/three hops with four/12 distractors. Each arm/prefix has 32 cases from eight families. Pilot seed 161803 is separate from the two main seeds.

**Selection rule.** Require recipient/donor T3 label compliance ≥98%, joint recipient-and-donor T3 correctness ≥50%, recipient T3 accuracy ≥75%, and recipient T3−T1 gain ≥5 points. Among passing arms/prefixes, maximize the native gain, then joint accuracy and compliance with fixed tie breaks. No intervention outcomes are available to select on.

| Hops | Distractors | Prefix | Cases | Format compliance | Both roles T3 correct | Recipient T1 | Recipient T3 | Gain, pp | Passes gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | Answer: | 32 | 100.00% | 90.62% | 50.00% | 93.75% | +43.75 | Yes — selected |
| 2 | 4 | The answer is | 32 | 100.00% | 93.75% | 68.75% | 93.75% | +25.00 | Yes |
| 2 | 12 | Answer: | 32 | 100.00% | 71.88% | 65.62% | 78.12% | +12.50 | Yes |
| 2 | 12 | The answer is | 32 | 100.00% | 68.75% | 71.88% | 75.00% | +3.12 | No |
| 3 | 4 | Answer: | 32 | 100.00% | 40.62% | 34.38% | 78.12% | +43.75 | No |
| 3 | 4 | The answer is | 32 | 100.00% | 46.88% | 40.62% | 78.12% | +37.50 | No |
| 3 | 12 | Answer: | 32 | 100.00% | 34.38% | 25.00% | 56.25% | +31.25 | No |
| 3 | 12 | The answer is | 32 | 100.00% | 28.12% | 31.25% | 56.25% | +25.00 | No |

**Selected design:** two hops, four distractors, `Answer:` prefix. Its pilot gain is 43.75 points, but it was selected for a large gain on only eight graph families; the held-out main estimate below is the meaningful test of generalization.

**Main intervention design.** Each of 800 held-out cases has five native forwards plus 64 intervention/check forwards: pass 2 or 3 × query-subject or final anchor × Q/K/V/MLP/QK × relevant/unrelated/random source (60 conditions), plus four all-channel self-patches. Total: **51,200 condition evaluations, including 3,200 self checks**, and **55,200 main forwards** before per-replica smoke checks.

The substituted object is the raw retrieved message before the native keep/gain gate. The recipient state is preserved and the gate recomputes normally. Random replacement adds isotropic noise to the clean recipient message with the same donor-minus-clean edit norm at each site. Norm matching is against the clean reference; it is not guaranteed against the live trajectory after preceding edits. It matches the relevant-donor edit norm, not the unrelated-donor edit norm. No claim of equal perturbation magnitude across all three sources is warranted.

## 9. Held-out lookup accuracy and replication

**Data.** 100 new families per main seed (271828 and 314159), four permutations each: 200 independent families and 800 cases. All are the pilot-selected two-hop/four-distractor design. This is a new dataset, not a retest of the original cohorts.

**Evaluation.** Correctness is exact unrestricted full-vocabulary next-token accuracy, interpreted using the recipient's current option mapping. Intervals are 95% percentile bootstrap intervals over independent graph families (2,000 resamples, seed 42), keeping permutations together. Every family receives equal weight. All four permutations are present in the all-valid set, so its weighted rate equals the ordinary case rate.

| Dataset | Cases | Families | Passes | Correct | Accuracy % [95% CI] | Format compliance |
| --- | --- | --- | --- | --- | --- | --- |
| All main | 800 | 200 | T1 | 561/800 (70.12%) | 70.12 [66.75, 73.50] | 100.00% |
| All main | 800 | 200 | T2 | 689/800 (86.12%) | 86.12 [83.37, 89.00] | 100.00% |
| All main | 800 | 200 | T3 | 762/800 (95.25%) | 95.25 [93.12, 97.12] | 100.00% |
| Seed 271828 | 400 | 100 | T1 | 274/400 (68.50%) | 68.50 [63.75, 73.25] | 100.00% |
| Seed 271828 | 400 | 100 | T2 | 340/400 (85.00%) | 85.00 [80.00, 89.25] | 100.00% |
| Seed 271828 | 400 | 100 | T3 | 378/400 (94.50%) | 94.50 [91.25, 97.25] | 100.00% |
| Seed 314159 | 400 | 100 | T1 | 287/400 (71.75%) | 71.75 [66.75, 76.50] | 100.00% |
| Seed 314159 | 400 | 100 | T2 | 349/400 (87.25%) | 87.25 [83.50, 90.75] | 100.00% |
| Seed 314159 | 400 | 100 | T3 | 384/400 (96.00%) | 96.00 [92.75, 98.50] | 100.00% |

| Dataset | Paired T3−T1 accuracy gain, pp [95% CI] |
| --- | --- |
| All main | 25.12 [22.00, 28.50] |
| Seed 271828 | 26.00 [22.00, 29.75] |
| Seed 314159 | 24.25 [19.25, 29.51] |

The role comparison below reports exact pooled counts and family-weighted accuracy intervals. Inside the primary population, different families can retain different numbers of permutations, so the weighted rate can differ from the pooled fraction.

| Population | Role | Cases | Correct at T3 | Family-weighted accuracy % [CI] | Format compliance |
| --- | --- | --- | --- | --- | --- |
| all_valid | recipient | 800 | 762 | 95.25 [93.12, 97.12] | 100.00% |
| all_valid | donor | 800 | 753 | 94.12 [92.00, 96.00] | 100.00% |
| all_valid | unrelated | 800 | 762 | 95.25 [93.00, 97.38] | 100.00% |
| primary | recipient | 716 | 716 | 100.00 [100.00, 100.00] | 100.00% |
| primary | donor | 716 | 716 | 100.00 [100.00, 100.00] | 100.00% |
| primary | unrelated | 716 | 682 | 95.38 [93.21, 97.42] | 100.00% |

The primary subset makes recipient and relevant-donor T3 accuracy 100% by construction, while unrelated-donor correctness is not an eligibility criterion. Therefore the control sources are structurally comparable but not fully matched on native correctness or edit norm. This limitation matters when interpreting differences as content-specific effects.

**Suggested blog wording.** “On 200 held-out synthetic lookup families, additional native passes improved accuracy from 70.1% to 95.3%, a 25.1-point increase. The improvement appeared in both independently generated main seeds, with 100% answer-label compliance at every pass.”

This supports a clean behavioral effect on the selected task. It does not measure how much of the gain is caused by any particular message channel, nor establish generalization to three-hop problems, other response prefixes, or real benchmarks.

## 10. All donor-transplant conditions

**Primary population.** Recipient and relevant donor must both be correct in native T3 before intervention: **716 cases across all 200 families**. Eligibility is decided before examining transplant outcomes. Each family averages its eligible permutations, and families receive equal weight; therefore reported rates need not equal a pooled correct-count fraction.

**Outcomes.** “Redirect” means the recipient's constructed counterfactual answer; “donor answer” means the donor's semantic answer mapped into the recipient's choices; “unchanged” means the original recipient semantic answer. Other-choice and invalid-format outcomes are retained, not filtered away. “Donor-label agreement” is separately tabulated in the supplement and is not itself evidence of copying, because a correct unchanged answer can share that label by chance.

All 20 relevant-donor conditions are shown below. Single-channel edits span all 12 core layers at the named pass and anchor; QK edits both channels jointly. Percentages are family-weighted point estimates. Full outcome intervals and controls for every population are in the companion tables.

| Pass / anchor / channel | Redirect | Donor answer | Unchanged | Other choice | Invalid |
| --- | --- | --- | --- | --- | --- |
| p2_query_subject_q | 0.17% | 0.00% | 99.71% | 0.12% | 0.00% |
| p2_query_subject_k | 0.75% | 0.12% | 99.12% | 0.00% | 0.00% |
| p2_query_subject_v | 0.46% | 0.00% | 99.54% | 0.00% | 0.00% |
| p2_query_subject_mlp | 0.42% | 0.00% | 99.58% | 0.00% | 0.00% |
| p2_query_subject_q-k | 0.67% | 0.00% | 99.33% | 0.00% | 0.00% |
| p2_final_q | 0.17% | 0.00% | 99.71% | 0.12% | 0.00% |
| p2_final_k | 0.58% | 0.00% | 99.42% | 0.00% | 0.00% |
| p2_final_v | 0.62% | 0.00% | 99.38% | 0.00% | 0.00% |
| p2_final_mlp | 0.17% | 0.12% | 99.71% | 0.00% | 0.00% |
| p2_final_q-k | 0.29% | 0.00% | 99.71% | 0.00% | 0.00% |
| p3_query_subject_q | 0.42% | 0.00% | 99.58% | 0.00% | 0.00% |
| p3_query_subject_k | 0.58% | 0.12% | 99.17% | 0.12% | 0.00% |
| p3_query_subject_v | 1.17% | 0.12% | 98.71% | 0.00% | 0.00% |
| p3_query_subject_mlp | 0.12% | 0.12% | 99.75% | 0.00% | 0.00% |
| p3_query_subject_q-k | 0.29% | 0.12% | 99.58% | 0.00% | 0.00% |
| p3_final_q | 0.96% | 0.00% | 98.92% | 0.12% | 0.00% |
| p3_final_k | 0.33% | 0.00% | 99.67% | 0.00% | 0.00% |
| p3_final_v | 0.87% | 0.00% | 99.12% | 0.00% | 0.00% |
| p3_final_mlp | 0.71% | 0.12% | 99.17% | 0.00% | 0.00% |
| p3_final_q-k | 0.17% | 0.00% | 99.83% | 0.00% | 0.00% |

**Control comparison.** The primary metric is the paired change in redirect rate, relevant donor minus each control. Rates are percentages; differences are percentage points with exploratory 95% family-bootstrap intervals. These 40 contrasts are not multiplicity-adjusted. Zero-width intervals from no observed events do not prove the true rate is zero.

| Condition | Relevant redirect | Random redirect | Unrelated redirect | Relevant−random, pp [CI] | Relevant−unrelated, pp [CI] |
| --- | --- | --- | --- | --- | --- |
| p2_query_subject_q | 0.17% | 0.25% | 0.58% | -0.08 [-0.75, 0.42] | -0.42 [-0.92, 0.00] |
| p2_query_subject_k | 0.75% | 0.71% | 0.54% | 0.04 [-0.75, 1.00] | 0.21 [-0.71, 1.25] |
| p2_query_subject_v | 0.46% | 0.62% | 0.79% | -0.17 [-1.00, 0.58] | -0.33 [-1.12, 0.33] |
| p2_query_subject_mlp | 0.42% | 0.17% | 0.58% | 0.25 [-0.33, 0.83] | -0.17 [-0.67, 0.25] |
| p2_query_subject_q-k | 0.67% | 0.42% | 1.38% | 0.25 [-0.33, 0.92] | -0.71 [-2.13, 0.54] |
| p2_final_q | 0.17% | 0.29% | 0.33% | -0.12 [-0.38, 0.00] | -0.17 [-0.50, 0.00] |
| p2_final_k | 0.58% | 0.00% | 0.00% | 0.58 [0.00, 1.33] | 0.58 [0.00, 1.33] |
| p2_final_v | 0.62% | 0.12% | 0.58% | 0.50 [0.00, 1.17] | 0.04 [-0.62, 0.62] |
| p2_final_mlp | 0.17% | 0.00% | 0.29% | 0.17 [0.00, 0.50] | -0.12 [-0.38, 0.00] |
| p2_final_q-k | 0.29% | 0.46% | 0.46% | -0.17 [-0.67, 0.25] | -0.17 [-0.50, 0.00] |
| p3_query_subject_q | 0.42% | 0.25% | 0.42% | 0.17 [0.00, 0.50] | 0.00 [-0.50, 0.50] |
| p3_query_subject_k | 0.58% | 0.00% | 0.42% | 0.58 [0.00, 1.33] | 0.17 [-0.42, 0.96] |
| p3_query_subject_v | 1.17% | 0.17% | 2.08% | 1.00 [0.25, 2.00] | -0.92 [-2.29, 0.25] |
| p3_query_subject_mlp | 0.12% | 0.25% | 0.54% | -0.12 [-0.75, 0.38] | -0.42 [-1.09, 0.00] |
| p3_query_subject_q-k | 0.29% | 0.12% | 0.96% | 0.17 [0.00, 0.50] | -0.67 [-1.46, -0.12] |
| p3_final_q | 0.96% | 0.46% | 0.54% | 0.50 [-0.46, 1.75] | 0.42 [-0.50, 1.71] |
| p3_final_k | 0.33% | 0.71% | 0.29% | -0.38 [-1.00, 0.00] | 0.04 [-0.33, 0.50] |
| p3_final_v | 0.87% | 0.71% | 0.96% | 0.17 [0.00, 0.50] | -0.08 [-0.58, 0.38] |
| p3_final_mlp | 0.71% | 0.71% | 0.71% | 0.00 [-0.38, 0.38] | 0.00 [-0.38, 0.38] |
| p3_final_q-k | 0.17% | 0.67% | 0.54% | -0.50 [-1.29, 0.21] | -0.38 [-0.88, 0.00] |

**Interpretation.** No primary condition has a strictly positive lower 95% bound against both controls. In the largest observed contrast versus random, pass-3 subject-position V messages redirect 1.17% of family-weighted cases, versus 0.17% for random but 2.08% for unrelated donors. Its gain over random is 1.00 points [0.25, 2.00], while the unrelated comparison is −0.92 [−2.29, 0.25]. The relevant-donor events occur in only seven eligible cases from seven families. This does not establish a donor-specific intermediate lookup code.

Donor semantic answer copying is also rare (the largest family-weighted point estimate is 0.125%). Mostly unchanged answers, however, do not establish that no relevant information was present: a narrowly placed transplant may fail to control the representation used by the recipient, and the native gate may attenuate or transform the edit.

## 11. Secondary populations and seed consistency

**Method.** Secondary analyses retain all valid cases, remove donor-label/counterfactual-label collisions from the primary group, or restrict the primary group to native T1-wrong/T3-correct cases. They are predeclared subsets, not filters chosen for transplant success. Native-flip refers to a correct prediction transition, not a separate randomized treatment.

| Population | Cases | Families | Definition |
| --- | --- | --- | --- |
| all_valid | 800 | 200 | All main cases, including native mistakes |
| primary | 716 | 200 | Recipient and relevant donor correct at native T3 |
| primary_no_label_collision | 540 | 198 | Primary, excluding donor answer-label = recipient counterfactual-label |
| native_flip | 200 | 140 | Primary and recipient wrong at native T1 / correct at T3 |

| Population | Relevant redirect % | Random redirect % | Unrelated redirect % | Relevant−random, pp [CI] | Relevant−unrelated, pp [CI] |
| --- | --- | --- | --- | --- | --- |
| all_valid | 5.12% | 4.12% | 5.88% | 1.00 [0.38, 1.75] | -0.75 [-1.75, 0.12] |
| primary | 1.17% | 0.17% | 2.08% | 1.00 [0.25, 2.00] | -0.92 [-2.29, 0.25] |
| primary_no_label_collision | 1.43% | 0.17% | 1.98% | 1.26 [0.25, 2.65] | -0.55 [-2.23, 1.22] |
| native_flip | 2.74% | 0.71% | 6.07% | 2.02 [0.24, 4.40] | -3.33 [-6.43, -0.71] |

The table above uses the same pass-3 subject-V condition throughout, highlighted after observing the primary random-control contrast; it is not a newly confirmed primary endpoint. The supplement includes every tested condition in every population.

In the all-valid population, 35/800 cases (4.375%) already predict the constructed counterfactual answer in the unedited T3 baseline. A raw redirect rate in that population is therefore not a count of newly induced redirects. The primary population excludes these native mistakes by requiring recipient correctness before the edit.

| Seed | Primary cases / families | Relevant redirect % | Random redirect % | Unrelated redirect % | Relevant−random, pp [CI] | Relevant−unrelated, pp [CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 271828 | 348 / 100 | 0.75% | 0.00% | 3.08% | 0.75 [0.00, 2.00] | -2.33 [-4.83, -0.50] |
| 314159 | 368 / 100 | 1.58% | 0.33% | 1.08% | 1.25 [0.25, 2.75] | 0.50 [-0.50, 1.75] |

**Blog interpretation.** Removing label collisions does not yield a clear relevant-donor advantage over unrelated donors. Among native-flip cases, unrelated donors actually induce more counterfactual answers in this highlighted condition. The unrelated comparison also changes sign between main seeds. Consequently, the robust behavioral improvement with looping should not be presented as mechanistic confirmation of semantic routing by these transplants.

## 12. Integrity checks and scope limits

The following checks assess implementation and execution integrity, not the truth of a mechanistic hypothesis.

| Check | Observed result | Meaning |
| --- | --- | --- |
| Checkpoint loading, both rounds | No missing/unexpected/mismatched keys or conversion errors recorded | Supports loader consistency, not equivalence to a separate inference engine |
| Original Coda/native pass-boundary parity | Maximum absolute logit error 0 | Native shortened-pass readouts match replay at tested boundaries |
| Original self-bank patches | 1,434 checks; maximum error 0 | Self substitution preserves the native result |
| Original scale=1 identity | 717 checks; maximum error 0 | Identity scaling does not alter logits |
| Follow-up token audit | All 256 pilot and 800 main cases pass all-role boundary/position checks | No entity-token filtering in this new dataset |
| Follow-up per-replica hook smoke checks | Both replicas passed before pilot and main; 192 captured vectors per smoke | Expected channel/pass/anchor capture coverage |
| Follow-up per-case self patches | 3,200 checks; maximum absolute logit error 0 | Self substitution preserves the native result |
| Follow-up intervention coverage | 800 unique IDs; 200 families ×4 permutations; all 64 conditions per case | No missing main cases or conditions |
| Follow-up patch hits | 12 per single channel; 24 for QK; 48 for all-channel self | Edits reach all expected core-layer sites |
| Follow-up actual donor edits | All 16,000 relevant-donor condition evaluations have positive mean clean-reference edit norm | Small behavioral effects are not caused by literal zero donor substitutions |
| Runtime outcome | Follow-up completed with status 0; 55,200 main forwards plus pilot/smoke | Successful execution; no residual worker failure in this run |

| Unperformed or unresolved item | Status / consequence |
| --- | --- |
| Independent native-precision engine parity | Not run; BF16 results have no vLLM/SGLang/native-engine comparison |
| Flagship Inkling-2-Mini transfer | Not run; findings describe the varloop research checkpoint |
| Real benchmarks (GPQA, MMLU-Pro, BBH, MuSiQue) | Adapters exist, but no completed results in these two runs |
| More than three passes | Not part of either reported experiment round |
| Full-position / layer-localized replication | Original main edits were final-token; follow-up uses two anchors but sweeps all core layers for each selected channel |
| Probe / feature-direction identification | No fitted bridge feature or specific error representation was causally isolated |
| Original complete matched cohorts | Only 98 targets have both easy and hard controls; new study does not fill these missing matches |
| Original format/token-selection confounds | Documented, not repaired post-hoc |
| Null transplant interpretation | No evidence of reliable redirection in this design does not imply absence of information or absence of internal reasoning |
| Generalization of the follow-up | Main evaluation is the pilot-selected two-hop/four-distractor arm and Answer: prefix |
| Statistical multiplicity and dependence | Intervals exploratory; original prompt bootstrap omits some synthetic-family dependence; follow-up uses graph-family bootstrap |
| Provenance limitation | Requested checkpoint revision is pinned; model config's resolved_revision field is null in recorded provenance |

## 13. Suggested blog structure and wording

### Opening: additional computation changes answers

> We studied a variable-loop research checkpoint of Inkling on tasks with immediate answers rather than generated reasoning traces. On a new, held-out synthetic lookup set, accuracy improved from 70.1% at one pass to 95.3% at three passes. The gain appeared in both main seeds, and every native prediction complied with the answer-label format.

Use the held-out accuracy table as the lead result. Describe the pilot selection and the narrow two-hop task distribution alongside it.

### Mechanistic result: message pathways and the native gate mix matter

> In an earlier cohort selected for wrong-at-one-pass/correct-at-three-pass behavior, removing QK or MLP message writes at the final prompt position substantially reduced recovered-answer accuracy. Altering the keep/forget mix also caused losses. These interventions show dependence on the message machinery within this selected cohort, but do not identify the information that machinery carries.

Use the full ablation matrix, paired-control sensitivity table, and the selection/matching caveats. Do not phrase selected-cohort drops as model-wide average damage.

### The harder test: can we transplant an intermediate lookup?

> We constructed donor/recipient problems that distinguish following a donor's intermediate entity from copying its final answer. Most message transplants left the recipient's answer unchanged. A small effect relative to norm-matched noise did not exceed the unrelated-donor control, so this experiment did not establish donor-specific intermediate routing.

Include both controls in the same table or figure. The existing automatically generated figure omits the unrelated control and uses a 0–100% vertical axis, so it should not be the sole blog visualization of the transplant result. The tables in Sections 10–11 make this limitation visible.

### Closing scope statement

> The results provide behavioral evidence that additional native passes improve this lookup task and conditional causal evidence that message and gate operations affect recovered answers. They leave open where intermediate computations are represented and how to intervene on them selectively.

Avoid claiming a solved latent reasoning circuit, a universal staged-computation mechanism, or a speedup. A useful honest post can explain why the clean behavioral gain survived replication while the more specific content-transplant hypothesis did not.

## 14. Artifact index and statistical conventions

All source paths below are relative to the repository root. Raw data/results are stored locally and on d6, and are ignored by Git; the Markdown report is a numerical snapshot that can be read without the raw files. Existing local result images can be opened through the links.

| Artifact | Contents |
| --- | --- |
| results/varloop-d6-gpu0-3/screen/merged.jsonl | All 4,000 original screening records, including 365 exclusions |
| results/varloop-d6-gpu0-3/cohorts.jsonl; cohort_report.json | Selected prompts, annotations, matching and available cohort counts |
| results/varloop-d6-gpu0-3/{coda,gates,interventions,patches}/merged.jsonl | Original per-prompt readouts, gate/routing values, ablations and bank patches |
| results/varloop-d6-gpu0-3/analysis/statistics.json | Saved original prompt-level/paired bootstrap estimates |
| results/varloop-d6-gpu0-3/analysis/control_matching_audit.json | Earlier post-hoc capacity audit, format checks and paired-control contrasts |
| results/lookup-routing-v1/pilot_report.json; selection.json | Every pilot arm/prefix and selected configuration |
| data/lookup-routing-v1/{pilot,main}.jsonl | Frozen graph families, role prompts and executable counterfactual answers |
| results/lookup-routing-v1/main/merged.jsonl | 800 raw main rows with native scores and all 64 conditions |
| results/lookup-routing-v1/analysis/statistics.json | All population and per-seed family-bootstrap estimates |
| results/lookup-routing-v1/analysis/{condition_rates,paired_redirect_contrasts,outcomes}.csv | Long-form condition rates, paired differences and individual outcomes |
| docs/lookup_routing_study.md | Prospective design, thresholds, intervention implementation and launch details |
| docs/experimental_results_full_tables.md | Exhaustive saved aggregate estimates plus descriptive readout/gate/patch breakdowns |

**Units and inference.** Accuracy/rates are percentages; differences in those rates are percentage points (pp). Probability deltas expressed in pp refer to the change in probability ×100, not a relative percentage increase. Logit margins, entropy in nats, L2 norms and projection shares retain their own units. Unless a table explicitly labels an interval, it is a descriptive mean/count with no interval attached. All intervals are exploratory 95% percentile bootstrap intervals with 2,000 resamples and seed 42; saved original analysis consumes one seeded RNG across statistics, whereas the follow-up resets its bootstrap RNG for each aggregate. No intervals are adjusted for searching across conditions. Zero-event bootstrap intervals underestimate uncertainty about rare unseen events and must not be read as exact population bounds.

**Data dependence.** Original inference resamples prompts or matched prompt pairs; synthetic siblings and format variants can be correlated. Follow-up inference resamples graph families and keeps label permutations together, so 800 cases are not treated as 800 independent graphs. Primary eligibility can leave different numbers of permutations per family; each retained family still receives equal weight. Native T3 accuracy of 100% inside the primary population is true by its definition and must not replace the all-valid 95.25% result.

**Additional descriptive calculations in this report.** The original screen, Coda/gate/routing means, exact bank-patch counts, pilot role scores/continuations, and the T3-bank→T2 gain are reconstructed from completed raw records. Held-out native T3−T1 paired gain intervals and source-role accuracy intervals are recomputed from the same main records using the registered family-bootstrap procedure. Saved ablation, matched-control, and lookup condition intervals are copied from their existing result artifacts. No new GPU inference, threshold changes, or post-outcome cohort selection was performed to make this report.
