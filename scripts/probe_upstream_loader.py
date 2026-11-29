#!/usr/bin/env python
"""Standalone upstream loading check: intentionally imports no inkling_interp code.

Run under either the experiment environment or an isolated Transformers release.
The default factory/precision follow Hugging Face's public Inkling example.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import signal
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="thinkingmachines/TML-d24-varloop-research")
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--output", required=True, help="JSON state, updated before and after loading"
    )
    parser.add_argument("--factory", choices=("auto", "concrete"), default="auto")
    parser.add_argument("--backend-mode", choices=("upstream", "reference"), default="upstream")
    parser.add_argument("--max-memory-gib", type=int, default=36)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--skip-forward", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        stage="starting",
        model=args.model_id,
        revision=args.revision,
        factory=args.factory,
        backend_mode=args.backend_mode,
        python=platform.python_version(),
        environment={
            name: os.environ.get(name)
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_DEVICE_ORDER",
                "USE_HUB_KERNELS",
                "HF_DEACTIVATE_ASYNC_LOAD",
                "HF_HOME",
            )
        },
    )

    def save(stage, **values):
        report.update(stage=stage, **values)
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, default=str) + "\n")
        temp.replace(output)
        print(json.dumps({"stage": stage, **values}, default=str), flush=True)

    def interrupted(signum, frame):
        save("interrupted", signal=signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    save("importing")
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForMultimodalLM, AutoTokenizer
    from transformers.models.inkling2_loop import Inkling2LoopForConditionalGeneration

    config = AutoConfig.from_pretrained(args.model_id, revision=args.revision)
    auto_class = AutoModelForMultimodalLM._model_mapping[type(config)]
    factory = (
        AutoModelForMultimodalLM if args.factory == "auto" else Inkling2LoopForConditionalGeneration
    )
    save(
        "metadata_checked",
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda_runtime=torch.version.cuda,
        model_type=config.model_type,
        auto_model_class=auto_class.__name__,
        auto_matches_experiment_class=auto_class is Inkling2LoopForConditionalGeneration,
        checkpoint_quantization=getattr(config, "quantization_config", None),
    )
    if args.metadata_only:
        save("metadata_only_complete")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Full loading probe requires CUDA")
    kwargs = dict(
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="auto",
        output_loading_info=True,
        max_memory={i: f"{args.max_memory_gib}GiB" for i in range(torch.cuda.device_count())},
    )
    if args.backend_mode == "reference":
        kwargs.update(
            attn_implementation="eager", experts_implementation="eager", use_kernels=False
        )
    save("loading", load_kwargs=kwargs)
    start = time.monotonic()
    try:
        model, info = factory.from_pretrained(args.model_id, **kwargs)
        model.eval().requires_grad_(False)
        llm = model.model.language_model
        if dataclasses.is_dataclass(info):
            info = dataclasses.asdict(info)
        if not isinstance(info, dict):
            info = dict(info)
        errors = {
            name: info.get(name)
            for name in (
                "missing_keys",
                "mismatched_keys",
                "error_msgs",
                "conversion_errors",
            )
            if info.get(name)
        }
        expert_dtypes = sorted({str(layer.mlp.experts.gate_up_proj.dtype) for layer in llm.layers})
        save(
            "loaded",
            load_seconds=time.monotonic() - start,
            resolved_revision=getattr(model.config, "_commit_hash", None),
            loaded_class=type(model).__name__,
            loading_info=info,
            loading_errors=errors,
            expert_dtypes=expert_dtypes,
            parameters=sum(p.numel() for p in model.parameters()),
            device_map=getattr(model, "hf_device_map", {}),
            attention=llm.config._attn_implementation,
            experts=llm.config._experts_implementation,
            hub_kernels=model.use_kernels,
        )
        if errors:
            raise RuntimeError(f"Checkpoint loading reported integrity issues: {errors}")
        if args.skip_forward:
            save("load_only_complete")
            return
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 2 + 2? Answer with only the number."}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="none",
        )
        if text.endswith("<|end_message|>"):
            text += "<|message_model|><|content_text|>"
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(
            llm.embed_tokens.weight.device
        )
        llm.config.loop_num_passes = 1
        save("forward_started")
        start = time.monotonic()
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            values, ids = logits.softmax(-1).topk(5)
        save(
            "complete",
            forward_seconds=time.monotonic() - start,
            predictions=[
                dict(token=tokenizer.decode([i]), probability=p)
                for i, p in zip(ids.tolist(), values.tolist(), strict=True)
            ],
        )
    except Exception as exc:
        save("failed", error_type=type(exc).__name__, error=str(exc))
        raise


if __name__ == "__main__":
    main()
