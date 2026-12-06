from __future__ import annotations

import torch

from .hooks import HookSession, argument
from .metrics import token_metrics


class CodaCapture(HookSession):
    def __init__(self, wrapper, visits):
        super().__init__(wrapper)
        self.requested = set(visits)
        self.states = {}
        self.coda_kwargs = None

    def __enter__(self):
        super().__enter__()
        for index, layer in enumerate(self.wrapper.llm.layers):

            def capture(module, args, kwargs, output, index=index):
                if index == self.wrapper.end and self.coda_kwargs is None:
                    self.coda_kwargs = {
                        k: v for k, v in kwargs.items() if k not in {"cache", "past_key_values"}
                    }
                if self.visits not in self.requested:
                    return
                blocks = argument(args, kwargs, 1, "block_states")
                hidden = argument(args, kwargs, 0, "hidden_states")
                # HF marks the START of a six-layer block, not its last layer.
                # At that start the incoming partial block is committed externally.
                if module.is_block_boundary:
                    blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
                self.states[self.visits] = (
                    output.detach().to("cpu", copy=True),
                    blocks.detach().to("cpu", copy=True),
                )

            self.add(layer.register_forward_hook(capture, with_kwargs=True))
        return self


@torch.inference_mode()
def decode_state(wrapper, state, coda_kwargs, run_coda=True):
    """Replay the full token sequence through native Coda layers, norm and softcap.

    Full sequences preserve short-convolution and attention dependencies. The
    existing Accelerate dispatch hooks move each layer's positional arguments.
    """
    hidden, blocks = state
    dtype = wrapper.llm.embed_tokens.weight.dtype
    if run_coda:
        for layer in wrapper.llm.layers[wrapper.end :]:
            device = next(layer.parameters()).device
            hidden, blocks = hidden.to(device), blocks.to(device)
            kwargs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in coda_kwargs.items()
            }
            kwargs.pop("cache_offset", None)
            new_hidden = layer(hidden, blocks, cache=None, **kwargs)
            if layer.is_block_boundary:
                blocks = torch.cat([blocks.to(hidden.device), hidden.unsqueeze(-2)], dim=-2)
            hidden = new_hidden
    device = wrapper.llm.final_input.query.device
    hidden = wrapper.llm.final_input(blocks.to(device), hidden.to(device))[0]
    device = wrapper.llm.norm.weight.device
    hidden = wrapper.llm.norm(hidden.to(device)).to(dtype)
    logits = wrapper.model.lm_head(hidden[:, -1:].to(wrapper.model.lm_head.weight.device)).float()
    logits = wrapper.model.logit_softcap(logits)
    return logits[0, -1]


@torch.inference_mode()
def run_coda(wrapper, encoded, settings):
    passes = settings["passes"]
    total = len(wrapper.llm.layers) + (passes - 1) * (wrapper.end - wrapper.start)
    visits = settings.get("visits")
    if visits is None:
        visits = list(range(wrapper.block_size - 1, total, wrapper.block_size))
    if any(v < 0 or v >= total for v in visits):
        raise ValueError(f"Invalid Coda visit for T={passes}; valid range 0..{total - 1}")
    with CodaCapture(wrapper, visits) as capture:
        final = wrapper.forward(encoded, passes)
    native = {passes: final}
    for t in (1, 2):
        if t <= passes and t not in native:
            native[t] = wrapper.forward(encoded, t)
    draft = int(native[1].argmax())
    tracked = {"draft": draft, "bridge": encoded.bridge}
    readouts = []
    for visit in visits:
        # Coda internal visits cannot be sent through the entire Coda again.
        core_end_visit = wrapper.end - 1 + (passes - 1) * (wrapper.end - wrapper.start)
        if core_end_visit < visit < total - 1:
            raise ValueError(
                "Only final visit is supported inside Coda; intermediate Coda replay is ambiguous"
            )
        logits = decode_state(
            wrapper, capture.states[visit], capture.coda_kwargs, run_coda=visit <= core_end_visit
        )
        row = dict(visit=visit, **token_metrics(logits, encoded.target, tracked))
        if (
            visit >= wrapper.end - 1
            and (visit - (wrapper.end - 1)) % (wrapper.end - wrapper.start) == 0
            and visit <= core_end_visit
        ):
            t = 1 + (visit - (wrapper.end - 1)) // (wrapper.end - wrapper.start)
            if t not in native:
                native[t] = wrapper.forward(encoded, t)
            error = float((logits.cpu() - native[t].cpu()).abs().max())
            row.update(
                pass_index=t,
                native_max_abs_error=error,
                parity_ok=error <= settings["parity_tolerance"],
            )
            if not row["parity_ok"]:
                raise RuntimeError(f"Coda/native parity failed at pass {t}: {error}")
        if visit == total - 1:
            error = float((logits.cpu() - final.cpu()).abs().max())
            row["final_max_abs_error"] = error
            if error > settings["parity_tolerance"]:
                raise RuntimeError(f"Final-state decoding parity failed: {error}")
        readouts.append(row)
    return {
        "readouts": readouts,
        "native": {str(t): token_metrics(z, encoded.target, tracked) for t, z in native.items()},
    }
