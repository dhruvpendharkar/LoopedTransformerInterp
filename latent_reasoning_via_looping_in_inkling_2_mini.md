# Project Outline: How Looping Enables Latent Reasoning in Inkling 2 Mini

## 1. Research Objective & Core Hypotheses

When **`thinkingmachines/TML-d24-varloop-research`** runs with chain-of-thought disabled (`reasoning_effort="none"`), increasing the number of middle-block passes from $T=1$ to $T=3$ produces large accuracy gains on multi-step reasoning tasks—without generating extra tokens. This sprint investigates **what mechanistic process drives those loop-induced gains** by contrasting three distinct hypotheses for "latent refinement":

| Hypothesis | Mechanistic Picture | Coda-Lens Trajectory (Pass 1 $\to$ Pass 3) | Gate Signature (`g_forget` vs. `g_message`) | Causal Ablation Prediction |
| :--- | :--- | :--- | :--- | :--- |
| **H1: Iterative Error-Correction** | Pass 1 computes a plausible heuristic/draft answer; Pass 2–3 detects conflict and overwrites it. | Pass 1 predicts a **confident wrong token** (low entropy); Pass 2–3 flips rank to the true answer. | **`g_forget` spikes selectively** on `Flip` tokens compared to `Easy Control` tokens. | Clamping `g_forget` to $0$ (keeping `g_message` active) destroys flip recovery because the wrong draft persists. |
| **H2: Staged Division of Labor** | Pass 1 computes intermediate sub-results (e.g., bridge entities/sub-expressions); Pass 2–3 composes them into the final answer. | Pass 1 surfaces **intermediate bridge tokens** (not the final answer); Pass 3 surfaces the final answer. | Similar `g_forget` / `g_message` norms across easy and hard tasks; consistent layer/pass specialization. | Transplanting Pass 3 messages into Pass 2 fails unless Pass 1 bridge features are intact. |
| **H3: Signal Sharpening / Re-Grounding** | Pass 1 already ranks the right answer near the top with low margin; Pass 2–3 amplifies signal-to-noise. | Pass 1 has **high entropy** with the correct token already in Top-5; Pass 2–3 monotonically sharpens logit margin. | Smooth, low-magnitude `g_message` updates; minimal `g_forget` erasure. | Scaling down `g_message` degrades accuracy gradually rather than causing sharp categorical flips. |

---

## 2. Hardware, Libraries & Environment Setup

### 2.1 Hardware & Precision Notes (Multi-RTX 6000)
* **Checkpoint footprint:** Both `thinkingmachines/TML-d24-varloop-research` and `thinkingmachines/Inkling-2-Mini` ship as ~20 GB checkpoints in native mixed precision (NVFP4 experts on layers 0–19, MXFP8 on layers 20–23, BF16 norms/gates/router).
* **Loading in `transformers` / NNsight:** Hugging Face `transformers` dequantizes NVFP4/MXFP8 layers to **BF16** at load time (~53 GB VRAM for weights + activations).
  * On **2x RTX 6000 Ada (48 GB each):** Use `device_map="auto"` with `dtype=torch.bfloat16` across 2 GPUs; use additional GPUs for data-parallel dataset screening.
  * On **RTX PRO 6000 Blackwell (96 GB):** Fits comfortably in BF16 on a single GPU, letting you run independent prompt shards across GPUs in parallel.
* **Critical Quantization Guardrail:** **Do not** load the model with `bitsandbytes` 4-bit quantization. Known issue in `transformers`/`trl`: 4-bit `bitsandbytes` forces `uint8` activations through the rank-64 message gates and breaks cross-pass routing.

### 2.2 Required Libraries & Installation
Create an isolated environment with `uv` (recommended) or `conda`. Because `inkling2_loop` support landed in late November 2026, pin `nnsight==0.8.3` and install `transformers` from the `add-inkling2-mini` branch (or verify your `transformers` version includes PR `#51050` / `inkling2_loop`).

```bash
# 1. Create environment
uv venv .venv --python 3.11
source .venv/bin/activate

# 2. Core interpretability & model stack
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install nnsight==0.8.3 \
  "transformers @ git+https://github.com/huggingface/transformers.git@add-inkling2-mini" \
  accelerate safetensors sentencepiece protobuf

# 3. Data, analysis & visualization
uv pip install datasets einops scipy scikit-learn pandas pyarrow tqdm plotly matplotlib seaborn

# 4. Optional: fast batch dataset filtering (vLLM or SGLang) & Looped Lens Challenge baseline
# uv pip install vllm
# git clone https://github.com/ndif-team/looped-lens-challenge
```

### 2.3 Minimal Local Setup & Variable-Pass Verification Script
You do **not** need to reload weights to sweep $T \in \{1, 2, 3, 4, 5\}$ on `TML-d24-varloop-research`—you can mutate `llm.config.loop_num_passes` in place between NNsight traces. Always pass `reasoning_effort="none"` to prevent the default (`0.9`) from triggering chain-of-thought tokens.

```python
import torch
from transformers import AutoProcessor
from nnsight import TransformersModel

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = TransformersModel(
    MODEL_ID,
    task="text-generation",
    dispatch=True,
    dtype=torch.bfloat16,
    device_map="auto",
)
llm = model.model.language_model

messages = [{"role": "user", "content": [{"type": "text", "text": "Compute (17 + 25) * 3. Answer with only the number."}]}]
inputs = processor.apply_chat_template(
    messages,
    reasoning_effort="none",  # Critical: forces latent reasoning (0.0 instead of default 0.9)
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)

for num_passes in [1, 2, 3]:
    llm.config.loop_num_passes = num_passes
    with model.trace(inputs):
        logits = model.output.logits[0, -1].save()
    top_tok = processor.tokenizer.decode([logits.argmax().item()])
    print(f"T={num_passes} -> top token: {top_tok!r}")
```

---

## 3. Architecture-Specific NNsight Hook Map

Inkling 2 Mini has **no single cumulative residual stream**. Every 6 layers form an Attention Residual block, and at each pass boundary the active state resets to the Prelude output while previous-pass Blocks 2 and 3 move to the message bank. Each looped layer (`layers[6..17]`) mixes each message into its target input via:

$$x' = (1 - g_{\text{forget}}) \odot x + g_{\text{message}} \odot m$$

*(Note: Goodfire's paper writes this identically as $\mathbf{x}' = \boldsymbol{\kappa} \odot \mathbf{x} + \boldsymbol{\gamma} \odot \mathbf{m}$, where $\boldsymbol{\kappa} = 1 - g_{\text{forget}}$ is the "keep" gate and $\boldsymbol{\gamma} = g_{\text{message}}$ is the "gain" gate.)*

| State / Module | What It Captures | Exact NNsight Access (`llm = model.model.language_model`) |
| :--- | :--- | :--- |
| **Active 6-layer block** | Running sum inside current 6-layer block only | `llm.layers[i].inputs[0][0]` (in) / `llm.layers[i].output` (out) |
| **Completed blocks** | Frozen 6-layer block sums from earlier depth | `llm.layers[i].inputs[0][1]` |
| **Cross-pass messages** | 4 retrieved messages $(Q, K, V, \text{MoE})$ for layer `i`, shape `(B, S, 4, H)` (Passes $\ge 2$) | `llm.layers[i].inputs[0][2]` or `llm.message_input.output` |
| **Message bank** | Previous pass Block 2 (L6–11) & Block 3 (L12–17) outputs | `llm.message_input.inputs[0][0]` and `llm.message_input.inputs[0][1]` |
| **Rank-64 cross-pass gates** | `g_forget` and `g_message` controllers (layers 6–17) | `layer.q_message_gate`, `k_message_gate`, `v_message_gate`, `mlp_message_gate` |
| **Sublayer gated inputs** | State entering MoE / Attention *after* block mix + message gating | `layer.post_attention_layernorm.input` (MoE); `layer.input_layernorm.input` (SWA) or `q_/k_/v_input_layernorm.input` (Global) |
| **Block-mix queries** | Learned depth-wise attention queries ($\alpha_i$) | `layer.attention_input.query`, `layer.mlp_input.query`, `llm.final_input.query` |
| **Pass loop iterator** | Index specific loop iterations inside `model.trace(...)` | `for pass_idx in tracer.iter[:num_passes]:` over `layers[6..17]` |

---

## 4. Dataset Selection & "3-Loop-Required" Filtering Pipeline

### 4.1 Design Principles for Latent-Reasoning Prompts
1. **Strict No-CoT (`reasoning_effort="none"`):** Forces multi-step computation into the 3 passes rather than output tokens.
2. **Single-Token or First-Token Verifiable Answer:** Prompts end with a tight answer prefix (e.g., `"Answer:"` or `"Final choice: ("`) so that the **last prompt token position** is unambiguously where latent reasoning must converge.
3. **Explicit Intermediate Ground Truth (where possible):** Including tasks with a known intermediate "bridge" value/entity lets us test **H2 (Staged Computation)** directly via Coda-Lens.

### 4.2 Four Complementary Task Families
Selected to mirror the exact capability areas where `TML-d24-varloop-research` exhibits large empirical $T=1 \to T=3$ jumps (e.g., GraphWalks BFS: $21.1\% \to 63.2\%$; ComplexConstraints: $4.5\% \to 37.9\%$; GPQA Diamond: $69.6\% \to 84.2\%$):

| Task Family | Concrete Sources / Generators | Target Format | Why It Tests Latent Refinement |
| :--- | :--- | :--- | :--- |
| **1. Multi-Hop Factual Retrieval (Bridge-Entity)** | Filtered **MuSiQue** (2-hop & 3-hop) + synthetic 2-hop templates (*"What is the capital of the country where [Person] was born?"*) | Single/first entity token | Cleanest test of **H2 vs. H1**: we know the exact **bridge token** (e.g., `"Italy"`) and can measure if Pass 1 computes the bridge while Pass 2–3 retrieves the final answer (`"Rome"`). |
| **2. Nested Symbolic & Algorithmic State Tracking** | Synthetic **WorkspaceBench-style** nested arithmetic (`(a + b) * c - d`), small-graph **BFS / shortest-path reachability** (6–10 nodes), **BBH Tracking Shuffled Objects** | Single integer / node / letter | High controllability over step count and intermediate values; eliminates factual memorization confounds. |
| **3. Multi-Constraint Logical Deduction** | **BBH Logical Deduction** + synthetic 3-to-4-constraint ordering/assignment puzzles (inspired by ComplexConstraints) | Single choice letter / item | Prime candidate for **H1 (Error-Correction)**: greedy Pass-1 heuristics often satisfy Constraint 1 while violating Constraints 2–3, forcing Pass 2–3 revision. |
| **4. Non-Synthetic Hard Reasoning** | **GPQA Diamond** & **MMLU-Pro (Math/Logic/Physics subsets)** formatted as direct multiple-choice (`A`/`B`/`C`/`D`) without CoT | Single letter token (`A`–`J`) | Validates whether mechanisms found on synthetic/structured tasks generalize to realistic, hard knowledge-intensive reasoning. |

### 4.3 Stratified Filtering Protocol (Building the Contrastive Cohort)
Run greedy single-token forward passes (single forward pass per prompt—no slow autoregressive decoding required!) across $T \in \{1, 2, 3\}$ on a candidate pool of ~3,000–5,000 prompts (~10–15 minutes across multiple RTX 6000s).

For each prompt $i$ and pass count $T$, record:
* Top-1 predicted token $\hat{y}_i^{(T)}$
* Probability of ground-truth token $P^{(T)}(y_i^*)$
* Logit margin $\Delta_i^{(T)} = z^{(T)}(y_i^*) - \max_{y \neq y_i^*} z^{(T)}(y)$
* Predictive entropy $H_i^{(T)}$

Partition prompts into **four strictly filtered cohorts** (aiming for 150–300 prompts per cohort across the 4 task families):

1. **`Loop-Required` (Primary Target):** $\hat{y}^{(1)} \neq y^*$ and $\hat{y}^{(3)} = y^*$, with a **margin filter** ($\Delta^{(1)} \le -0.5$ and $\Delta^{(3)} \ge +0.5$) to eliminate noisy coin-flip boundary cases.
   * Sub-split into **`Flip@2`** (correct by $T=2$) and **`Flip@3`** (still wrong at $T=2$, flips only at $T=3$).
   * Further annotate **`Confident-Wrong@1`** ($\max_y P^{(1)}(y) \ge 0.5$ on a wrong token) vs. **`Uncertain@1`** (high entropy at $T=1$).
2. **`Loop-Invariant` (Easy Control):** $\hat{y}^{(1)} = \hat{y}^{(2)} = \hat{y}^{(3)} = y^*$ with $\Delta^{(1)} \ge +1.0$. Match prompt length and domain distribution to `Loop-Required`.
3. **`Loop-Degraded` (Negative Flip Diagnostic):** $\hat{y}^{(1)} = y^*$ and $\hat{y}^{(3)} \neq y^*$. Small bucket, but invaluable for diagnosing harmful over-refinement.
4. **`Always-Fail` (Hard Control):** Wrong at all $T \in \{1, 2, 3\}$. Controls for generic "hard prompt" entropy/uncertainty effects unrelated to successful reasoning.

---

## 5. Experimental Roadmap

### Phase 1: Observational Readouts via Coda-Lens (Testing H1 vs. H2 vs. H3)
Because standard logit lens fails inside the loop (NDIF/Goodfire showed target tokens rarely surface before visit 35), decode intermediate pass states using **Coda-Lens**—passing the completed blocks + active block at the end of Pass 1 (visit 17), Pass 2 (visit 29), and Pass 3 (visit 41) directly through Block 4 (`layers[18..23]`) and `llm.final_input`:
* **Metric 1A (Target & Draft Trajectories):** Plot Coda-Lens probability of $y^*$ (true answer), $\hat{y}^{(1)}$ (Pass-1 wrong draft), and predictive entropy $H$ at visits 5, 11, 17, 23, 29, 35, 41, and 47.
* **Metric 1B (Bridge-Token Probing — Families 1 & 2):** Track the rank and probability of the ground-truth **intermediate bridge token** (e.g., intermediate sum or hop-1 entity) at the end of Pass 1 vs. Pass 2 vs. Pass 3.
* **Cross-Check:** Compare **Coda-Lens** on `TML-d24-varloop-research` ($T=3$) against actual native $T=1$ and $T=2$ runs (since `varloop` was trained with $T \in [1, 5]$, native $T=1$ and $T=2$ outputs serve as a ground-truth check on whether Coda-Lens distorts Pass 1/2 states).

### Phase 2: Gate Dynamics & Information Flow Signatures
Log internal cross-pass control variables at the final prompt token across all 12 Core layers (`layers[6..17]`) on Passes 2 and 3, contrasting `Loop-Required` (`Confident-Wrong@1` vs. `Uncertain@1`) against `Loop-Invariant` controls:
* **Gate Magnitudes:** Record $\|g_{\text{forget}}\|_2$, $\|g_{\text{message}}\|_2$, and their ratio $\|g_{\text{forget}}\|_2 / \|g_{\text{message}}\|_2$ separately for `q_message_gate`, `k_message_gate`, `v_message_gate`, and `mlp_message_gate`.
* **Goodfire Input-Share Decomposition:** Compute the normalized contribution share $s_w = \frac{\mathbf{c}_w \cdot \mathbf{x}'}{\|\mathbf{x}'\|^2}$ of current-pass vs. previous-pass Block 2 and Block 3 writes, plus cross-loop attention weights $(\beta_2, \beta_3)$.
* **Key Statistical Test:** Run a controlled difference-in-differences comparison between `Loop-Required` and `Loop-Invariant` (and `Always-Fail`) prompts: does `g_forget` elevate **specifically when a Pass-1 wrong hypothesis must be overwritten**?

### Phase 3: Causal Interventions (Moving Beyond Correlation)
Observational gate spikes could merely correlate with difficulty. Use NNsight interventions on `Loop-Required` prompts to establish causality:

1. **Forget-Gate vs. Message-Gate Dissociation:**
   * Intervention A (*No-Erase*): On Pass 2 (or Pass 3), clamp $g_{\text{forget}} \leftarrow 0$ while keeping $g_{\text{message}}$ intact. If **H1** holds, `Confident-Wrong@1` flips should collapse while `Uncertain@1` flips remain largely intact.
   * Intervention B (*Mean-Ablate Message*): Replace $g_{\text{message}} \odot m$ with its dataset mean from `Loop-Invariant` prompts. Measures total causal dependence on prompt-specific cross-pass messages.
2. **Channel-Selective Ablation (`{Q, K}` vs. `{V}` vs. `{MoE}`):**
   * Zero out cross-pass message injection strictly in `{q, k}`, strictly in `{v}`, or strictly in `{mlp}` on Passes 2–3.
   * Separates **attention re-aiming** (Pass 2/3 using Q/K messages to attend to new context tokens—likely dominant in Multi-Hop / BFS) from **local token-wise MoE recomputation** (likely dominant in Arithmetic / Deduction).
3. **Cross-Pass Message Patching (Clean $\leftrightarrow$ Corrupted & Pass-Skipping):**
   * *Minimal-Pair Patching:* On synthetic pairs differing by one constraint/number (e.g., `(17 + 25) * 3` vs. `(17 + 25) * 4`), patch the message bank (`llm.message_input.inputs[0]`) from prompt A into prompt B at Pass 2 vs. Pass 3 to localize which pass encodes the intermediate result vs. final operation.
   * *Pass-Skipping Test:* Transplant Pass 3's messages directly into Pass 2 of a $T=2$ run to test whether Pass 2 is strictly a sequential bottleneck.

### Phase 4: Transfer Check to Flagship `Inkling-2-Mini` & Extrapolation ($T=4, 5$)
* Because `TML-d24-varloop-research` and fixed-loop `Inkling-2-Mini` differ slightly in post-training, run Phases 1–3 (specifically Coda-Lens trajectories, gate signatures, and channel ablations) on **`thinkingmachines/Inkling-2-Mini`** over the filtered `Loop-Required` cohort to confirm all mechanistic findings transfer.
* Optionally evaluate $T=4, 5$ on `Flip@3` and `Always-Fail` prompts to check whether `g_message` norms decay once the model hits a fixed point.

---

## 6. Proposed Repository Layout & 7-Day Sprint Schedule

```text
inkling-latent-refinement/
├── configs/
│   └── eval_tasks.yaml            # Prompt templates, answer extractors, margin thresholds
├── data/
│   ├── raw/                       # Candidate pools (MuSiQue, BBH, GPQA, synthetic generators)
│   └── cohorts/                   # Filtered Loop-Required, Easy Control, Neg-Flip, Always-Fail
├── src/
│   ├── model_wrapper.py           # NNsight loader, variable loop_num_passes helper, hook registry
│   ├── datasets.py                # Synthetic nested-math / BFS / constraint generators + loaders
│   ├── coda_lens.py               # Coda-Lens (Block 4 bypass) + native T=1/2/3 comparison
│   ├── gate_logger.py             # Rank-64 g_forget/g_message, beta_2/3, input-share s_w logger
│   └── interventions.py           # Forget/message clamps, channel ablations, message-bank patching
├── scripts/
│   ├── 01_filter_cohorts.py       # Multi-GPU T=1,2,3 screening + margin filtering
│   ├── 02_run_coda_lens.py        # Phase 1 trajectories + bridge-token ranking
│   ├── 03_log_gates.py            # Phase 2 observational gate & routing sweep
│   └── 04_run_interventions.py    # Phase 3 causal ablations + Phase 4 Inkling-2-Mini check
└── notebooks/
    └── analysis_figures.ipynb     # Plots comparing H1 vs H2 vs H3 across all 4 task families
```

| Day | Milestone | Concrete Deliverable |
| :--- | :--- | :--- |
| **Day 1** | Environment & Smoke Test | Local BF16 NNsight setup on RTX 6000s; verify `loop_num_passes` sweep, `reasoning_effort="none"`, and exact gate hook shapes (`q/k/v/mlp_message_gate`). |
| **Day 2** | Dataset Construction & Cohort Filtering | Generate/load ~4,000 prompts across the 4 families; run multi-GPU $T \in \{1, 2, 3\}$ screen; save balanced `Loop-Required` (`Flip@2`, `Flip@3`) and control cohorts. |
| **Day 3** | Phase 1: Coda-Lens & Bridge Probing | Run Coda-Lens across all visits on filtered cohorts; check `Confident-Wrong@1` vs. `Bridge@1` vs. `Uncertain@1` prevalence per task family. |
| **Day 4** | Phase 2: Gate & Routing Signatures | Harvest `g_forget`, `g_message`, $(\beta_2, \beta_3)$, and input-share $s_w$ across `Loop-Required` vs. controls; test whether `g_forget` tracks error-correction flips. |
| **Day 5** | Phase 3A: Gate & Channel Ablations | Run `g_forget=0` clamps and `{Q, K}` vs. `{V}` vs. `{MoE}` message ablations across task families to isolate where refinement causally lives. |
| **Day 6** | Phase 3B & 4: Message Patching & Transfer | Run minimal-pair message-bank patching and verify main findings on fixed-loop `thinkingmachines/Inkling-2-Mini` (plus $T=4, 5$ check). |
| **Day 7** | Synthesis & Write-Up | Compile figures separating H1/H2/H3 by task family, document failure cases (`Loop-Degraded`), and polish a short research note (or adapt the Coda-Lens findings for the Looped Lens Challenge). |

---

## 7. Key Pitfalls & Sanity Checks

* **Silent CoT Leakage:** Double-check the tokenized prompt from `apply_chat_template(..., reasoning_effort="none")` to confirm the chat template injects the `0.0` effort signal and does not emit a `<think>` token as the top-1 prediction on Pass 1 or Pass 3. If it does, prefill the assistant turn right after the empty thought block so logits reflect the actual answer token.
* **Precision Parity Spot-Check:** Since `transformers` dequantizes NVFP4/MXFP8 weights to BF16, spot-check a random 100-prompt sample of your `Loop-Required` cohort against native-precision inference (e.g., SGLang/vLLM) to ensure BF16 dequantization isn't artificially creating or erasing flips.
* **Per-Pass KV Cache Isolation:** When doing multi-token activation patching (e.g., patching a bridge entity computed at an *earlier* token position), remember that Pass 2 at the final token only attends to **Pass 2 KV states** of earlier tokens—patching an earlier token's Pass 1 state won't reach the final token directly unless it propagates through that earlier token's Pass 2 message bank.
* **Control for Tokenization Splits:** Multi-digit numbers or rare entity names may split into multiple subwords. Score exact first-token probabilities on unambiguous answer formats (single choices, 1–2 digit numbers, or single-token entities) or sum log-probabilities over the full target token sequence via teacher forcing.