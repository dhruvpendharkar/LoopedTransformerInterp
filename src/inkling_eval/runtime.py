"""Validated BF16 loader, retained from the completed experiments.

The archived loader is left byte-for-byte intact for historical reproducibility.
This runtime retains its checkpoint conversion and native hook contract.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import platform

import torch


def validate_loading_info(info):
    """Reject incomplete or failed checkpoint conversion before any experiment."""
    problems = {
        name: info.get(name)
        for name in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")
        if info.get(name)
    }
    if problems:
        raise RuntimeError(f"Checkpoint loading failed integrity checks: {problems}")
    return {
        "missing_keys": [],
        "mismatched_keys": [],
        "error_msgs": [],
        "conversion_errors": {},
        "unexpected_keys": sorted(info.get("unexpected_keys", [])),
    }


class ModelWrapper:
    def __init__(self, model, tokenizer, settings, processor=None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.processor = processor or tokenizer
        self.settings = settings
        if hasattr(model.model, "language_model"):
            self.llm = model.model.language_model
        else:
            self.llm = model.model
        self.config = self.llm.config
        self.start = self.config.loop_layer_index_start
        self.end = self.config.loop_layer_index_end
        self.block_size = self.config.n_layers_per_attn_res_block
        self._validate_hooks()

    @classmethod
    def load(cls, settings):
        import transformers
        from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

        if settings.get("device", "cuda") != "cuda":
            raise ValueError("Checkpoint jobs require CUDA; CPU tests use tiny random models")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run checkpoint jobs on the cluster.")
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError(
                        f"GPU {index} lacks native BF16 support. Verify the RTX 6000 generation."
                    )
        # Do not accept alternate quantizers: all interventions require floating activations.
        forbidden = {"load_in_4bit", "load_in_8bit", "quantization_config"} & set(settings)
        if forbidden:
            raise ValueError(f"Quantization overrides are unsupported: {forbidden}")
        if not settings.get("dequantize", True):
            raise ValueError("Interpretability runs require dequantize: true")
        kwargs = dict(
            revision=settings["revision"],
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
            experts_implementation=settings.get("experts_implementation", "eager"),
            use_kernels=settings.get("use_kernels", False),
            output_loading_info=True,
            max_memory={
                i: f"{settings['max_memory_gib']}GiB" for i in range(torch.cuda.device_count())
            },
        )
        # Preserve the checkpoint quantization method, enabling its own dequantizer.
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(settings["id"], revision=settings["revision"])
        quantization = getattr(config, "quantization_config", None)
        if quantization:
            q = dict(quantization) if isinstance(quantization, dict) else quantization.to_dict()
            if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "NVFP4":
                raise ValueError(
                    "Unsupported checkpoint quantization; use the original Inkling checkpoint or dense BF16"
                )
            # The pinned model-specific conversion mapping dequantizes NVFP4 AND
            # MXFP8 experts. modelopt is checkpoint metadata, not a runtime quantizer.
            # HF intentionally bypasses unknown modelopt; do not replace its config.
        # These experiments are text-only; loading an image processor would add
        # an unnecessary torchvision dependency. The tokenizer has the same template.
        tokenizer = AutoTokenizer.from_pretrained(settings["id"], revision=settings["revision"])
        model, loading_info = Inkling2LoopForConditionalGeneration.from_pretrained(
            settings["id"], **kwargs
        )
        loading_summary = validate_loading_info(loading_info)
        mapping = getattr(model, "hf_device_map", {})
        if any(str(v) in {"cpu", "disk"} for v in mapping.values()):
            raise RuntimeError(
                "Model spilled to CPU/disk. Increase GPUs per worker or GPU memory budget."
            )
        for layer in model.model.language_model.layers:
            if (
                not layer.mlp.experts.gate_up_proj.is_floating_point()
                or not layer.mlp.experts.down_proj.is_floating_point()
            ):
                raise RuntimeError(
                    "Expert weights were not dequantized; verify the pinned Transformers conversion mapping"
                )
        wrapper = cls(model, tokenizer, settings)
        wrapper.provenance = {
            "model": settings["id"],
            "requested_revision": settings["revision"],
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "transformers_source": json.loads(
                importlib.metadata.distribution("transformers").read_text("direct_url.json")
                or "null"
            ),
            "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "device_map": {k: str(v) for k, v in mapping.items()},
            "precision": "BF16 with model-designated FP32 modules",
            "cache": False,
            "attention_implementation": wrapper.config._attn_implementation,
            "experts_implementation": wrapper.config._experts_implementation,
            "hub_kernels_enabled": bool(model.use_kernels),
            "checkpoint_loading": loading_summary,
            "packages": {
                name: importlib.metadata.version(name) for name in ("accelerate", "safetensors")
            },
        }
        return wrapper

    def _validate_hooks(self):
        required = ("layers", "message_input", "final_input", "norm", "embed_tokens")
        if not all(hasattr(self.llm, attr) for attr in required):
            raise RuntimeError(
                "Unsupported Inkling hook layout; install the pinned Transformers revision"
            )
        for layer in self.llm.layers[self.start : self.end]:
            for channel in ("q", "k", "v", "mlp"):
                gate = getattr(layer, f"{channel}_message_gate", None)
                if gate is None or not all(
                    hasattr(gate, x) for x in ("forget_gate_proj", "message_gate_proj")
                ):
                    raise RuntimeError("Gate projection contract changed")
        if not hasattr(self.model, "logit_softcap"):
            raise RuntimeError("The native logit softcap is required for Coda-Lens parity")

    @property
    def input_device(self):
        return self.llm.embed_tokens.weight.device

    @contextlib.contextmanager
    def passes(self, number):
        if number < 1:
            raise ValueError("Pass count must be positive")
        old = self.config.loop_num_passes
        self.config.loop_num_passes = number
        try:
            yield
        finally:
            self.config.loop_num_passes = old
