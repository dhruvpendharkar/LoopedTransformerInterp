from __future__ import annotations

from dataclasses import dataclass

from .gate_logger import CHANNELS
from .hooks import HookSession, argument, replace_argument


@dataclass(frozen=True)
class Intervention:
    name: str
    kind: str  # no_erase, scale_message, mean_message
    passes: tuple[int, ...] = (2, 3)
    channels: tuple[str, ...] = CHANNELS
    scale: float = 1.0
    positions: str = "final"
    layers: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.kind not in {"no_erase", "scale_message", "mean_message"}:
            raise ValueError(f"Unknown intervention {self.kind}")
        if self.positions not in {"final", "all"}:
            raise ValueError("positions must be final or all")
        if any(p < 2 for p in self.passes) or not set(self.channels) <= set(CHANNELS):
            raise ValueError("Message gates exist only from Pass 2; check passes/channels")
        if self.kind == "mean_message" and self.positions != "final":
            raise ValueError(
                "Control means are final-token estimates; mean ablation requires positions=final"
            )


class GateIntervention(HookSession):
    """Modify projection logits for no-erase; modify gated write for message tests.

    Gate outputs are float32 in the native architecture. Message ablation keeps
    (1 - forget)*x intact, distinguishing erasure from write suppression.
    """

    def __init__(self, wrapper, spec, means=None):
        super().__init__(wrapper)
        self.spec, self.means = spec, means
        self.gain = {}
        self.hits = 0

    def enabled(self, index, channel):
        return (
            self.pass_index in self.spec.passes
            and channel in self.spec.channels
            and (self.spec.layers is None or index in self.spec.layers)
        )

    def __enter__(self):
        super().__enter__()
        for index in range(self.wrapper.start, self.wrapper.end):
            for channel in self.spec.channels:
                gate = getattr(self.wrapper.llm.layers[index], f"{channel}_message_gate")
                key = (index, channel)

                def forget(module, args, output, index=index, channel=channel):
                    if self.enabled(index, channel) and self.spec.kind == "no_erase":
                        modified = output.clone()
                        modified[:, -1:] = 0 if self.spec.positions == "final" else modified[:, -1:]
                        if self.spec.positions == "all":
                            modified.zero_()
                        self.hits += 1
                        return modified

                def gain(module, args, output, index=index, channel=channel, key=key):
                    if self.enabled(index, channel) and self.spec.kind != "no_erase":
                        self.gain[key] = output.float().tanh()

                def post(module, args, output, index=index, channel=channel, key=key):
                    if not self.enabled(index, channel) or self.spec.kind == "no_erase":
                        return
                    _, message = args
                    selection = slice(-1, None) if self.spec.positions == "final" else slice(None)
                    write = self.gain.pop(key)[:, selection] * message[:, selection].float()
                    if self.spec.kind == "scale_message":
                        replacement = self.spec.scale * write
                    else:
                        if self.means is None:
                            raise ValueError("mean_message requires control means")
                        mean_key = (self.pass_index, index, channel)
                        replacement = (
                            self.means[mean_key].to(write.device).view(1, 1, -1).expand_as(write)
                        )
                    modified = output.clone()
                    modified[:, selection] += replacement - write
                    self.hits += 1
                    return modified

                self.add(gate.forget_gate_proj.register_forward_hook(forget))
                self.add(gate.message_gate_proj.register_forward_hook(gain))
                self.add(gate.register_forward_hook(post))
        return self


class BankCapture:
    def __init__(self, wrapper):
        self.wrapper, self.banks, self.calls = wrapper, {}, 0

    def __enter__(self):
        def capture(module, args, kwargs):
            p = 2 + self.calls // (self.wrapper.end - self.wrapper.start)
            self.calls += 1
            if p not in self.banks:
                self.banks[p] = tuple(
                    argument(args, kwargs, i, name).detach().cpu().clone()
                    for i, name in enumerate(("block_states", "partial_block_states"))
                )

        self.handle = self.wrapper.llm.message_input.register_forward_pre_hook(
            capture, with_kwargs=True
        )
        return self

    def __exit__(self, *exc):
        self.handle.remove()


class BankPatch:
    """Patch actual previous-pass bank inputs before query-based retrieval."""

    def __init__(self, wrapper, bank, target_pass, positions="final", drop_block2=False):
        if target_pass < 2 or positions not in {"final", "all"}:
            raise ValueError("Bank patches require a target pass >= 2 and final/all positions")
        self.wrapper, self.bank, self.target_pass = wrapper, bank, target_pass
        self.positions, self.drop_block2 = positions, drop_block2
        self.calls, self.hits = 0, 0

    def __enter__(self):
        def patch(module, args, kwargs):
            p = 2 + self.calls // (self.wrapper.end - self.wrapper.start)
            self.calls += 1
            if p != self.target_pass:
                return
            for i, name in enumerate(("block_states", "partial_block_states")):
                original = argument(args, kwargs, i, name)
                source = self.bank[i].to(original.device, original.dtype)
                if source.shape[2:] != original.shape[2:]:
                    raise ValueError("Donor/recipient bank shapes differ")
                replacement = original.clone()
                if self.positions == "all":
                    if source.shape != original.shape:
                        raise ValueError(
                            "All-position patch requires equal sequence lengths and explicit token alignment"
                        )
                    replacement.copy_(source)
                else:
                    replacement[:, -1:] = source[:, -1:]
                if self.drop_block2 and i == 0:
                    selection = slice(-1, None) if self.positions == "final" else slice(None)
                    replacement[:, selection].zero_()
                args, kwargs = replace_argument(args, kwargs, i, name, replacement)
            self.hits += 1
            return args, kwargs

        self.handle = self.wrapper.llm.message_input.register_forward_pre_hook(
            patch, with_kwargs=True
        )
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def default_interventions(settings):
    passes = tuple(settings["target_passes"])
    common = dict(channels=tuple(settings["channels"]), positions=settings["positions"])
    result = [Intervention(f"no_erase_p{p}", "no_erase", passes=(p,), **common) for p in passes]
    result.append(Intervention("no_erase_all", "no_erase", passes=passes, **common))
    for name, channels in (("qk", ("q", "k")), ("v", ("v",)), ("mlp", ("mlp",))):
        result.append(
            Intervention(
                f"ablate_{name}",
                "scale_message",
                passes=passes,
                channels=channels,
                scale=0,
                positions=settings["positions"],
            )
        )
    for scale in settings["message_scales"]:
        result.append(
            Intervention(
                f"message_scale_{scale:g}", "scale_message", passes=passes, scale=scale, **common
            )
        )
    return result
