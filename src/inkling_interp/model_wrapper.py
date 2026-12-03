from __future__ import annotations

import contextlib
import importlib.metadata
import json
import platform
import re
from dataclasses import dataclass

import torch


class InvalidExample(ValueError):
    """An auditable exclusion, not an infrastructure/model failure."""


@dataclass
class Encoded:
    inputs: dict
    target: int
    bridge: int | None
    answer_ids: list[int]
    prompt_tokens: int
    rendered: str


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


def encode_prompt(tokenizer, settings, example, device="cpu", processor=None):
    """Shared CPU/GPU prompt encoding; no weights are needed for token audits."""
    processor = processor or tokenizer
    messages = [{"role": "user", "content": [{"type": "text", "text": example.prompt}]}]
    rendered = processor.apply_chat_template(
        messages, reasoning_effort="none", tokenize=False, add_generation_prompt=True
    )
    # Confirm the template actually consumes reasoning_effort, not just a permissive kwarg.
    high = processor.apply_chat_template(
        messages, reasoning_effort="high", tokenize=False, add_generation_prompt=True
    )
    if high == rendered:
        raise RuntimeError("Chat template ignores reasoning_effort; no-CoT cannot be verified")
    if re.search(r"Thinking effort level:\s*0(?:\.0)?<\|end_message\|>", rendered) is None:
        raise RuntimeError("Template does not contain the verified zero-effort system signal")
    prefill = settings.get("assistant_prefill", "auto")
    if prefill == "auto":
        header = "<|message_model|><|content_text|>"
        if rendered.endswith(header):
            pass
        elif rendered.endswith("<|message_model|>"):
            rendered += "<|content_text|>"
        elif rendered.endswith("<|end_message|>"):
            rendered += header
        else:
            raise RuntimeError(
                "Unknown assistant boundary; inspect the template and set assistant_prefill explicitly"
            )
    else:
        rendered += prefill
    rendered += settings.get("response_prefix", "")
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
    prompt_ids = inputs["input_ids"][0].tolist()
    if len(prompt_ids) > settings["max_tokens"]:
        raise InvalidExample(
            f"Prompt has {len(prompt_ids)} tokens; limit={settings['max_tokens']}"
        )
    prefix = settings.get("answer_prefix", "")
    if prefix and not prefix.isspace():
        raise ValueError(
            "answer_prefix may contain only whitespace; put text in assistant_prefill"
        )
    answer = prefix + example.answer
    # Check continuation in context, including boundary merges.
    full_ids = tokenizer.encode(rendered + answer, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise InvalidExample(
            "Answer merges across prompt boundary; revise assistant_prefill/answer_prefix"
        )
    answer_ids = full_ids[len(prompt_ids) :]
    if not answer_ids:
        raise InvalidExample("Empty answer token sequence")
    if settings.get("require_single_token", True) and len(answer_ids) != 1:
        raise InvalidExample(
            f"Answer is {len(answer_ids)} tokens; strict screening requires one"
        )
    # An initial whitespace-only token is not a verifiable first answer token.
    if not tokenizer.decode(answer_ids[:1]).strip():
        raise InvalidExample("First answer token is whitespace; use single choice labels")
    bridge = None
    if example.bridge:
        ids = tokenizer.encode(
            rendered + prefix + example.bridge, add_special_tokens=False
        )
        if ids[: len(prompt_ids)] == prompt_ids and len(ids) > len(prompt_ids):
            bridge = ids[len(prompt_ids)]
    return Encoded(
        {k: v.to(device) for k, v in inputs.items()},
        answer_ids[0],
        bridge,
        answer_ids,
        len(prompt_ids),
        rendered,
    )


class ModelWrapper:
    """BF16, no-cache eager inference with a strict hook contract.

    PyTorch hooks target the same modules as NNsight; this avoids depending on
    tracing/iteration semantics and permits CPU integration tests of real layers.
    """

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

    def encode(self, example):
        return encode_prompt(self.tokenizer, self.settings, example, self.input_device, self.processor)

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

    @torch.inference_mode()
    def forward(self, encoded, passes, validate_answer_boundary=True):
        with self.passes(passes):
            logits = (
                self.model(**encoded.inputs, use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
        prediction = self.tokenizer.decode([int(logits.argmax())]).strip().lower()
        if validate_answer_boundary and (
            prediction in {"<think>", "<|content_thinking|>"}
            or int(logits.argmax()) in set(self.tokenizer.all_special_ids)
        ):
            raise RuntimeError(
                f"No-CoT/answer-boundary check failed: top token {prediction!r}. Inspect smoke output and assistant_prefill."
            )
        return logits

    @torch.inference_mode()
    def sequence_log_probability(self, encoded, passes):
        """Teacher-forced full-target likelihood; separate from first-token cohorts."""
        ids = encoded.inputs["input_ids"]
        suffix = torch.tensor([encoded.answer_ids], device=ids.device)
        all_ids = torch.cat([ids, suffix], -1)
        with self.passes(passes):
            z = (
                self.model(
                    input_ids=all_ids,
                    attention_mask=torch.ones_like(all_ids),
                    use_cache=False,
                    logits_to_keep=0,
                )
                .logits[0, ids.shape[1] - 1 : -1]
                .float()
            )
        y = suffix[0].to(z.device)
        return float(z.log_softmax(-1).gather(-1, y[:, None]).sum())
