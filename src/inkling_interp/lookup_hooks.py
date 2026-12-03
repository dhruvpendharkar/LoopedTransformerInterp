"""Capture and transplant retrieved messages before the native keep/gain gate."""

from __future__ import annotations

import torch

from .hooks import HookSession, argument, replace_argument

CHANNELS = ("q", "k", "v", "mlp")


class MessageCapture(HookSession):
    def __init__(self, wrapper, positions):
        super().__init__(wrapper)
        self.positions, self.messages = positions, {}

    def __enter__(self):
        super().__enter__()
        for index in range(self.wrapper.start, self.wrapper.end):
            for channel in CHANNELS:
                gate = getattr(self.wrapper.llm.layers[index], f"{channel}_message_gate")

                def capture(module, args, kwargs, index=index, channel=channel):
                    if self.pass_index < 2:
                        return
                    m = argument(args, kwargs, 1, "message")
                    for anchor, pos in self.positions.items():
                        key = (self.pass_index, index, channel, anchor)
                        self.messages[key] = m[:, pos : pos + 1].detach().float().cpu().clone()

                self.add(gate.register_forward_pre_hook(capture, with_kwargs=True))
        return self


class MessagePatch(HookSession):
    def __init__(
        self, wrapper, recipient, source, positions, *, target_pass, channels, anchor, mode, seed=0
    ):
        super().__init__(wrapper)
        if target_pass not in (2, 3) or not set(channels) <= set(CHANNELS):
            raise ValueError("Unsupported pass/channel")
        if mode not in ("donor", "unrelated", "random", "self") or anchor not in positions:
            raise ValueError("Unsupported patch/control")
        self.positions, self.target_pass, self.channels = positions, target_pass, channels
        self.anchor, self.mode, self.hits = anchor, mode, 0
        self.replacements, self.clean_norms = {}, []
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for index in range(wrapper.start, wrapper.end):
            for channel in channels:
                key = (target_pass, index, channel, anchor)
                clean = recipient[key]
                replacement = clean if mode == "self" else source[key]
                if mode == "random":
                    delta = replacement - clean
                    noise = torch.randn(clean.shape, generator=rng)
                    replacement = clean + noise * (delta.norm() / noise.norm().clamp_min(1e-20))
                self.replacements[(index, channel)] = replacement
                self.clean_norms.append(float((replacement - clean).norm()))

    def __enter__(self):
        super().__enter__()
        for index in range(self.wrapper.start, self.wrapper.end):
            for channel in self.channels:
                gate = getattr(self.wrapper.llm.layers[index], f"{channel}_message_gate")

                def patch(module, args, kwargs, index=index, channel=channel):
                    if self.pass_index != self.target_pass:
                        return
                    m = argument(args, kwargs, 1, "message")
                    pos = self.positions[self.anchor]
                    replacement = self.replacements[(index, channel)].to(m.device, m.dtype)
                    if replacement.shape != m[:, pos : pos + 1].shape:
                        raise ValueError("Donor/recipient message dimensions differ")
                    modified = m.clone()
                    modified[:, pos : pos + 1] = replacement
                    self.hits += 1
                    return replace_argument(args, kwargs, 1, "message", modified)

                self.add(gate.register_forward_pre_hook(patch, with_kwargs=True))
        return self
