# Native pre-action loop capture

Each model decision generates one structured action from the conversation available at that moment. Capture runs **only on the first next-token forward**, before any token of that action has been generated. Later generation forwards do not contribute activation features. No future observations, submitted source, trusted outcome or automatic class is included in the saved feature input.

The native actor runs three passes by default. Hooks count entry into core layer 6 and capture after core layer 17 on each pass. Captures preserve:

| Array | Exact meaning |
| --- | --- |
| `input_mean` | Mean input-token embedding over the available unpadded prefix |
| `input_last` | Embedding of the final prefix token |
| `pass_1_partial`, `pass_2_partial`, `pass_3_partial` | Output of layer 17 at the final prefix position, separately for each visit/pass |
| `pass_1_blocks`, `pass_2_blocks`, `pass_3_blocks` | The corresponding committed Block Attention Residual bank vectors at that token |
| `final_norm` | The native final normalized token state, before LM head/softcap |

The architecture maintains partial and committed block states. A `partial` vector is **not** described as the entire residual representation or a decoded reasoning step. Blocks are saved separately so later analyses can choose an explicit readout. No Coda replay or alternate shortened-pass policy is used to generate these features.

For every captured decision, a JSON sidecar includes the digest of the available message prefix, exact prefix token IDs, generated action token IDs, feature position/layer/pass count, top-32 native first-next-token logits, and an activation-file hash. The attempt journal links that decision to its actual action and observation. NPZ arrays are FP32 CPU copies, saved without object arrays or pickle.

The exact selected system prompt and all tool observations are retained in the conversation/step journal. Multi-turn rendering uses the pinned tokenizer's native template with the verified zero-reasoning-effort signal and assistant text header. Invalid action JSON consumes the action budget and is logged as invalid; it is never silently replaced with an invented model action. Prefixes are never truncated to fit a context limit.

Tests use the actual tiny Inkling Transformers classes with nonzero message gates. They require complete three-pass capture and exact logit identity with/without hooks. These tests do not establish full-checkpoint multi-turn behavior or parity with a fast serving engine.

The current actor uses uncached reference generation, retaining the previously validated eager attention/expert path. It is an initial correctness baseline, not an optimized rollout system. A fast/cached path and its logit/action parity checks should precede a large RL or long-horizon collection. No full-model job is launched by preparation or tests.

Later probe analysis must keep repeated continuations and prompt variants from the same base task together, compare against input/final-state baselines, and use reviewed behavior labels. Detection of a feature at one pass does not by itself establish an internal commitment, causal representation, or deployed oversight benefit.
