from __future__ import annotations

import torch

from .hooks import HookSession, argument
from .metrics import input_shares

CHANNELS = ("q", "k", "v", "mlp")


class GateLogger(HookSession):
    """Record actual tanh gates and signed current/message contribution shares.

    Message attention retrieves RMS-normalized bank values. Its two weights are
    beta_2 and beta_3; projection shares are computed AFTER message gating.
    """

    def __init__(self, wrapper, save_vectors=False):
        super().__init__(wrapper)
        self.records = []
        self.routing = []
        self.message_parts = {}
        self.vectors = {}
        self.save_vectors = save_vectors
        self._active = {}

    def __enter__(self):
        super().__enter__()

        def retrieval(module, args, kwargs, output):
            device = module.query.device
            # PyTorch hooks see arguments before Accelerate dispatch; place the
            # diagnostic reconstruction alongside the retrieval query explicitly.
            blocks = argument(args, kwargs, 0, "block_states")[:, -1:].to(device).float()
            partial = argument(args, kwargs, 1, "partial_block_states")[:, -1:].to(device).float()
            idx = argument(args, kwargs, 2, "loop_layer_idx")
            # Retrieval occurs before the target layer pre-hook increments the pass.
            p = 2 + (len(self.routing) // (4 * (self.wrapper.end - self.wrapper.start)))
            bank = module.norm(torch.cat([blocks, partial.unsqueeze(-2)], dim=-2))
            if bank.shape[-2] != 2:
                raise RuntimeError(f"Expected Block 2/3 message bank, got {bank.shape}")
            query = module.query[idx].float()
            beta = torch.einsum("qh,bskh->bsqk", query, bank) / bank.shape[-1] ** 0.5
            beta = beta.softmax(-1)
            parts = beta.unsqueeze(-1) * bank.unsqueeze(-3)
            reconstructed = parts.sum(-2)
            if not torch.allclose(
                reconstructed, output[:, -1:].to(device).float(), atol=2e-3, rtol=2e-3
            ):
                raise RuntimeError("Message attention reconstruction failed; hook contract changed")
            for channel_index, channel in enumerate(CHANNELS):
                self.message_parts[channel] = (
                    parts[:, :, channel_index, 0],
                    parts[:, :, channel_index, 1],
                )
                self.routing.append(
                    {
                        "pass": p,
                        "layer": self.wrapper.start + idx,
                        "channel": channel,
                        "beta_2": float(beta[0, 0, channel_index, 0]),
                        "beta_3": float(beta[0, 0, channel_index, 1]),
                    }
                )

        self.add(self.wrapper.llm.message_input.register_forward_hook(retrieval, with_kwargs=True))
        for index in range(self.wrapper.start, self.wrapper.end):
            layer = self.wrapper.llm.layers[index]
            for channel in CHANNELS:
                gate = getattr(layer, f"{channel}_message_gate")
                key = (index, channel)

                def pre(module, args, key=key):
                    x, message = args
                    self._active[key] = {"x": x[:, -1:].float(), "m": message[:, -1:].float()}

                def forget(module, args, output, key=key):
                    self._active[key]["forget"] = output[:, -1:].float().tanh()

                def gain(module, args, output, key=key):
                    self._active[key]["gain"] = output[:, -1:].float().tanh()

                def post(module, args, output, key=key, channel=channel, index=index):
                    active = self._active.pop(key)
                    f, g, x, m = (active[k] for k in ("forget", "gain", "x", "m"))
                    f_norm, g_norm = float(f.norm()), float(g.norm())
                    contributions = {"current": (1 - f) * x}
                    if channel in self.message_parts:
                        b2, b3 = self.message_parts[channel]
                        contributions.update(
                            block_2=g * b2.to(g.device), block_3=g * b3.to(g.device)
                        )
                    shares = input_shares(contributions, output[:, -1:])
                    self.records.append(
                        {
                            "pass": self.pass_index,
                            "layer": index,
                            "channel": channel,
                            "forget_l2": f_norm,
                            "message_l2": g_norm,
                            "forget_message_ratio": f_norm / max(g_norm, 1e-12),
                            "forget_mean": float(f.mean()),
                            "message_mean": float(g.mean()),
                            "message_write_l2": float((g * m).norm()),
                            "shares": shares,
                        }
                    )
                    if self.save_vectors:
                        self.vectors[(self.pass_index, index, channel)] = (
                            (g * m)[0, 0].detach().cpu()
                        )

                self.add(gate.register_forward_pre_hook(pre))
                self.add(gate.forget_gate_proj.register_forward_hook(forget))
                self.add(gate.message_gate_proj.register_forward_hook(gain))
                self.add(gate.register_forward_hook(post))
        return self
