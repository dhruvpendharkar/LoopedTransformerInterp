from __future__ import annotations

import torch


def token_metrics(logits, target, tracked=None, topk=5):
    """Full-vocabulary metrics in FP32; correct-token rank uses strict greater-than."""
    z = logits.detach().float().flatten()
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    logp = z.log_softmax(-1)
    p = logp.exp()
    values, indices = z.topk(min(topk, z.numel()))
    rival = z.clone()
    rival[target] = -torch.inf
    result = {
        "prediction": int(indices[0]),
        "correct": int(indices[0]) == target,
        "target_id": target,
        "target_probability": float(p[target]),
        "target_rank": int((z > z[target]).sum()) + 1,
        "margin": float(z[target] - rival.max()),
        "entropy": float(-(p * logp).sum()),
        "top_probability": float(p.max()),
        "top_ids": indices.tolist(),
        "top_probabilities": p[indices].tolist(),
    }
    if tracked:
        result["tracked"] = {
            name: {"id": tok, "probability": float(p[tok]), "rank": int((z > z[tok]).sum()) + 1}
            for name, tok in tracked.items()
            if tok is not None
        }
    return result


def input_shares(contributions, mixed):
    """Signed projection shares; negative shares are meaningful, never clamped."""
    x = mixed.float()
    denom = x.square().sum(-1).clamp_min(1e-20)
    return {
        name: ((value.float() * x).sum(-1) / denom).mean().item()
        for name, value in contributions.items()
    }
