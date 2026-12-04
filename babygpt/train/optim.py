"""Optimizers: AdamW with weight decay only on weight matrices (v1), and Muon + AdamW (v2).

Matrices (Linear weights, embeddings) get decayed; biases and LayerNorm gains don't,
since shrinking them toward zero only hurts.
"""

from __future__ import annotations

import torch
from torch import nn


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.parameters():  # parameters() lists the tied embedding only once
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_optimizer(
    model: nn.Module, lr: float, weight_decay: float, device: torch.device
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        param_groups(model, weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device.type == "cuda",  # faster single-kernel update on NVIDIA GPUs
    )


def zeropower_newton_schulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """The nearest orthogonal matrix to g (all singular values pushed to ~1), approximately.

    Five Newton-Schulz iterations with the coefficients from Keller Jordan's Muon. Run in
    float32: T4s have no bfloat16, and the iteration is a tiny cost next to a training step.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class MuonAdamW(torch.optim.Optimizer):
    """Muon for the blocks' weight matrices, AdamW for everything else, in one optimizer.

    Muon (MomentUm Orthogonalized by Newton-Schulz) takes the momentum of a matrix's
    gradient and replaces it with the nearest orthogonal matrix, so every direction of the
    update moves by the same amount instead of a few large directions dominating. It trains
    the nanoGPT speedrun and nanochat in fewer steps than AdamW. Embeddings, the output
    layer and norm gains aren't hidden-layer matrices, so they stay on AdamW.

    One optimizer (not two) keeps the training loops, the GradScaler and checkpoints as
    they were. Each group has ``muon`` True/False and its own ``base_lr``.
    """

    def __init__(self, groups: list[dict]) -> None:
        defaults = dict(
            lr=0.02, base_lr=0.02, weight_decay=0.0, muon=False, momentum=0.95, ns_steps=5,
            betas=(0.9, 0.95), eps=1e-8,
        )  # fmt: skip
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102 (same contract as torch optimizers)
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g, state = p.grad, self.state[p]
                if group["muon"]:
                    buf = state.setdefault("momentum", torch.zeros_like(g))
                    buf.lerp_(g, 1 - group["momentum"])
                    update = g.lerp(buf, group["momentum"])  # Nesterov momentum
                    update = zeropower_newton_schulz(update, group["ns_steps"])
                    # Same update size for wide and tall matrices.
                    update *= max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                    p.mul_(1 - lr * wd)
                    p.add_(update.to(p.dtype), alpha=-lr)
                else:
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    b1, b2 = group["betas"]
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.lerp_(g, 1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    bias1, bias2 = 1 - b1 ** state["step"], 1 - b2 ** state["step"]
                    p.mul_(1 - lr * wd)
                    denom = (v.sqrt() / bias2**0.5).add_(group["eps"])
                    p.addcdiv_(m, denom, value=-lr / bias1)
        return loss


def muon_groups(model: nn.Module, tc) -> list[dict]:
    """Muon for 2-D weights inside the transformer blocks; AdamW for the rest."""
    muon, decay, no_decay = [], [], []
    for name, p in model.named_parameters():  # lists the tied embedding only once
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and name.startswith("blocks."):
            muon.append(p)
        else:
            (decay if p.dim() >= 2 else no_decay).append(p)
    adam = dict(muon=False, lr=tc.lr, base_lr=tc.lr)
    return [
        dict(
            params=muon, muon=True, lr=tc.muon_lr, base_lr=tc.muon_lr,
            weight_decay=tc.muon_weight_decay, momentum=tc.muon_momentum,
        ),
        dict(params=decay, weight_decay=tc.weight_decay, **adam),
        dict(params=no_decay, weight_decay=0.0, **adam),
    ]  # fmt: skip


def optimizer_for(model: nn.Module, tc, device: torch.device) -> torch.optim.Optimizer:
    """The optimizer a TrainConfig asks for: ``adamw`` (v1) or ``muon`` (v2)."""
    if tc.optimizer == "muon":
        return MuonAdamW(muon_groups(model, tc))
    return make_optimizer(model, tc.lr, tc.weight_decay, device)
