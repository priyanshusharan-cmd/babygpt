"""Learning-rate schedules.

cosine: linear warmup, then cosine decay down to a floor (v1).
wsd:    warmup, stable, decay (v2). The rate stays at its peak, and only the last
        ``decay_steps`` glide down to the floor. A run can stop at any point of the stable
        phase and continue later, and the decay ("annealing") can be its own run on the
        best data. Decay shape 1 - sqrt (Hägele et al. 2024, "Scaling Laws and
        Compute-Optimal Training Beyond Fixed Training Durations").
"""

from __future__ import annotations

import math
from typing import Any


def get_lr(
    step: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
    schedule: str = "cosine",
    decay_steps: int = 0,
) -> float:
    """Learning rate for optimizer step ``step`` (0-based).

    Warmup ramps from lr/warmup_steps up to lr, because early gradients are large and
    noisy.
    """
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    if schedule == "wsd":
        decay_steps = min(decay_steps, max_steps - warmup_steps)  # short dry runs stay valid
        start = max_steps - decay_steps
        if step < start:
            return lr
        progress = (step - start) / max(1, decay_steps)
        return min_lr + (1.0 - math.sqrt(progress)) * (lr - min_lr)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - min_lr)


def lr_at(tc: Any, step: int) -> float:
    """get_lr with a TrainConfig's settings."""
    return get_lr(
        step, tc.lr, tc.min_lr, tc.warmup_steps, tc.max_steps, tc.schedule, tc.decay_steps
    )


def set_lr(optimizer: Any, lr: float, peak: float) -> None:
    """Apply the schedule to every parameter group.

    Groups can have their own peak rate (``base_lr``: Muon's matrices use a far higher one
    than AdamW's embeddings); each is scaled by the same schedule factor lr / peak.
    """
    for group in optimizer.param_groups:
        group["lr"] = group.get("base_lr", peak) * lr / peak
