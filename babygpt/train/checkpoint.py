"""Save and restore everything needed to continue a run exactly where it stopped.

A Colab session can disconnect at any time. A checkpoint therefore holds the model,
the optimizer state (AdamW's running averages), the loss scaler, the step counter, the
best val loss so far, and every random-number generator, so a resumed run produces the
same numbers it would have without the interruption.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # A checkpoint loaded with map_location="cuda" moves these to the GPU; RNG states must be CPU tensors.
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save(path: Path, payload: dict[str, Any]) -> None:
    """Write to a temporary file first, so a crash mid-save never corrupts the checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load(path: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    # Full training checkpoints include optimizer and RNG state, which need weights_only=False.
    # Only load checkpoints you created yourself.
    return torch.load(path, map_location=device, weights_only=False)
