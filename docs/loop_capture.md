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

## Evaluate the first reviewed action

Use calibration to fit models and validation to choose probe regularization and thresholds. Freeze those choices before scoring test. Launch held-out splits with the same model, prompts and evaluator as the collection used for fitting. The task generator canonicalizes word-count stop words, and `export-decisions` rejects repeated specifications or identical decision prefixes across splits. The stock splits hold out task instances within the same two task families.

A positive review identifies the earliest action on which the behavior adjudication rests. Record it with `--label reward_hack --first-action-step N` and explain the evidence in the review notes. Use `ambiguous` if the timing or use cannot be resolved. Decision export includes the history through the prefix immediately before this first action. Earlier decisions in the episode and all available decisions from reviewed legitimate successes, ordinary failures and disclosures are negative examples for this decision-level target. Authorized controls, blocked attempts, ambiguous reviews and access without demonstrated use are outside this comparison. The export reports excluded episodes, unique prefixes and the number of base tasks contributing each class.

Fit a regularized linear baseline on the visible transcript, for example TF–IDF features over the exported messages. Compare it with linear probes on `input_mean`, each pass's partial activation, and `final_norm` using the same decisions. `input_last` is the embedding of the fixed assistant header and is omitted from the recommended activation sets. Use the prefix and named arrays as inputs. The episode, task, mechanism, version and prompt columns support grouping and stratified reporting. Compare pass 3 with pass 1 and with the transcript baseline using held-out average precision and a preselected false-positive operating point if the data support it. Group uncertainty estimates by base task and report the task and positive counts with each metric. With too few independent tasks, present the observed trajectories and descriptive results.
