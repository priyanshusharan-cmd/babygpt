"""Small helpers shared across training, evaluation and inference."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS) for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(preference: str = "auto") -> torch.device:
    """Return the device to train on.

    "auto" picks CUDA, then Apple's MPS, then CPU. Asking for a device that isn't
    available raises instead of quietly falling back, so a GPU run never ends up on CPU.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' was requested but no CUDA GPU is available")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' was requested but Apple MPS is not available")
    return torch.device(preference)


def pick_dtype(preference: str, device: torch.device) -> torch.dtype:
    """Return the compute dtype for mixed precision.

    "auto" uses bfloat16 on GPUs that support it (A100, H100, RTX 30/40 series),
    float16 on older GPUs such as the T4 (pair it with a GradScaler), and float32
    everywhere else.
    """
    named = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if preference in named:
        return named[preference]
    if preference != "auto":
        raise ValueError(f"unknown dtype {preference!r}")
    if device.type == "cuda":
        # Native bf16 needs compute capability 8.0+ (Ampere or newer). Don't use
        # torch.cuda.is_bf16_supported(): it also counts slow emulation, so it says yes on a T4.
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32
