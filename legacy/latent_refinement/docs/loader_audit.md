# Inkling loader audit

Audit date: November 28, 2026 (America/Los_Angeles). Public source files on `main` can change; the experiment dependency is now pinned to the published Transformers **5.24.0** release.

## Public implementations inspected

| Source | Actual access/loading path | Comparison with this repository |
| --- | --- | --- |
| [Hugging Face release examples](https://huggingface.co/blog/inkling2mini#transformers) | `AutoModelForMultimodalLM`; published example explicitly uses BF16 and automatic device mapping | Same checkpoint family, precision request, and layer placement strategy. The auto factory resolves to our concrete class. |
| [NNsight/NDIF Inkling guide](https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/) | Local example: `TransformersModel`, image-text-to-text task, dispatch enabled, BF16, automatic device mapping. Other examples execute remotely on NDIF. | Same local precision/placement strategy. Our native hooks use the underlying Transformers modules directly. Remote examples do not demonstrate local checkpoint loading. |
| [Reading the Loop: public Jacobian-lens model wrapper](https://github.com/vedantpalit/looped-transformer-j-lens/blob/main/inkling_jlens/model.py) | `AutoTokenizer` and `Inkling2LoopForConditionalGeneration.from_pretrained`, BF16, one CUDA device; freezes parameters and reads `model.language_model` | Exact same tokenizer/model classes and text backbone. It also appends the assistant text header for direct answers. Its README calls for an 80 GB GPU; we distribute the model over two 48 GB cards. |
| [Jacobians project dependencies](https://github.com/vedantpalit/looped-transformer-j-lens/blob/main/pyproject.toml) | Transformers 5.24.0, PyTorch 2.15.0; explicitly documents dequantizing NVFP4/MXFP8 experts to BF16 | Confirms that expanded floating-point loading is used for public interpretability work. We adopted the same Transformers release. d6 retains its validated PyTorch 2.14.1 CUDA 12.6 build. |
| [Looped Lens Challenge starter](https://github.com/ndif-team/looped-lens-challenge/blob/main/submission/main.py) | Loads `AutoTokenizer`, creates an undispatched NNsight module tree, and executes traces with `remote=True` | Relevant hook/readout reference, but actual weights live on NDIF. It is not a local-memory comparison. The public dependency file pins Transformers 5.24.0 and torch 2.14.1. |
| [Public loop-speculation measurement script](https://huggingface.co/datasets/srisree/inkling2-loopspec-phase1/blob/main/phase1_agreement.py) | `AutoTokenizer` plus `AutoModelForMultimodalLM.from_pretrained`, BF16, CUDA device mapping; records prefill readouts | Independent example of the same BF16 access route for both checkpoints. Its dataset card explicitly notes dequantization and possible numerical differences from native-precision serving. |
| [Goodfire's Inkling analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini/) | Public architecture, information-flow, and Coda-Lens write-up; authors had early access to weights | The article does not link its loader or reproduction repository. The GitHub repository search `inkling org:goodfire-ai` returned zero results at audit time. This does not prove no public code exists elsewhere. We cannot verify Goodfire's dtype or loader. |

## What the comparison establishes

1. **Class selection matches.** In a fresh Transformers 5.24.0 environment, `AutoModelForMultimodalLM` resolves this checkpoint's `inkling2_loop` configuration to `Inkling2LoopForConditionalGeneration`. The standalone metadata probe verified that it is the same class object our wrapper selects.
2. **BF16 expansion is expected.** The original checkpoint's packed NVFP4/MXFP8 experts are expanded into floating-point tensors by the Inkling-specific conversion mapping. This uses substantially more VRAM than the approximately 20 GB stored checkpoint. Roughly 53 GB of floating-point weights and approximately 27 GB allocated on each of two GPUs are consistent with this route. Native quantized serving in other runtimes is a different loading/backend path.
3. **We do not implement a custom weight unpacker.** Our wrapper calls `from_pretrained`. The conversion occurs in upstream Transformers. We do not delete checkpoint quantization metadata or substitute bitsandbytes quantization.
4. **The weight conversion did not change between the compared versions.** `Inkling2LoopDequantizeExperts` was identical in Transformers 5.24.0 and our previous commit `518453161921c2e908a64913949dbaaafba64e3e`. The SHA256 of that class's inspected source section was `996e9d3b08892dfe89a61c9a2f1116f9689ef4fc8b62999dee710683fcddcd06` in both. The full model files are not identical: the development version refactored short-convolution handling and renamed a normalization epsilon attribute. We therefore pinned 5.24.0 to reduce version differences from public examples.
5. **Our backend overrides are deliberate.** Reference attention and reference MoE experts, with Hub replacements disabled, preserve inspectable module calls. Public examples often leave those backend defaults implicit. No project-authored CUDA or Triton kernels are involved.
6. **Loading integrity is now explicit.** The main wrapper requests `output_loading_info=True` and rejects missing weights, shape mismatches, conversion failures, or loader errors before experiments. Unexpected auxiliary keys are preserved in provenance for inspection. This supplements the floating-point expert-weight checks.

## Standalone upstream probe

`scripts/probe_upstream_loader.py` intentionally imports **no `inkling_interp` code**. It supports the public auto factory or the concrete class, a metadata-only check, checkpoint integrity reporting, load-only mode, and an optional single-pass forward. It updates its JSON artifact before loading, after successful loading, and after a completed forward, so an interrupted load cannot be reported as success.

Example on two selected GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 USE_HUB_KERNELS=0 HF_DEACTIVATE_ASYNC_LOAD=1 \
  python scripts/probe_upstream_loader.py \
    --revision 91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d \
    --output results/probes/upstream.json --skip-forward
```

`--backend-mode upstream` leaves backend selection to Transformers, apart from external environment flags. `--backend-mode reference` explicitly selects eager attention, eager experts, and no Hub kernel replacements. Neither mode performs experimental activation edits. `--metadata-only` resolves architecture/class metadata without allocating model weights and can run on CPU.

## d6 comparison performed

A separate environment was created at `/data/local/dhruvpendharkar/inkling-interp/probes/stable-5.24`, with Transformers **5.24.0** and PyTorch **2.14.1+cu126**. This left the experiment environment available while isolating the Transformers version.

- The metadata probe completed and confirmed the auto/concrete class match and original `modelopt`/`NVFP4` checkpoint metadata.
- The full existing 38-test experiment suite passed under the stable environment before the six new loading-integrity regression cases were added.
- The standalone public-style **load-only** test was then run with the same pinned checkpoint, BF16, two GPUs, a 36 GiB per-device budget, Hub kernels disabled, and sequential loading. It did not import our runner, wrapper, activation hooks, cohort code, or interventions.
- That independent load was interrupted by **SIGTERM** while its recorded stage was `loading`. Its signal recorder reported sender UID **0**, PID **2166021**, and signal code **0** (`SI_USER`). It did not return a successful loading report or reach a model forward.

Remote evidence is saved under the work directory in `probes/stable-metadata.json`, `probes/stable-upstream.json`, `probes/stable-signal.json`, and `logs/stable-upstream.log`.

**Conclusion:** our core BF16 loading strategy is consistent with public local interpretability implementations. The failure also occurs without our experiment stack and under the published stable Transformers release. This does not rule out loading-time CPU/GPU resource pressure triggering an external monitor. The termination reason still needs to be established; the signal record alone does not identify the responsible policy or prove that loading finished correctly. No full-checkpoint numerical parity, successful smoke test, or empirical hypothesis result is claimed.
