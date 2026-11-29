"""Learning-rate schedule: linear warmup, then cosine decay down to a floor."""

from __future__ import annotations

import math


def get_lr(step: int, lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Learning rate for optimizer step ``step`` (0-based).

    Warmup ramps from lr/warmup_steps up to lr, because early gradients are large and
    noisy. Cosine decay then glides from lr down to min_lr at max_steps.
    """
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr - min_lr)
