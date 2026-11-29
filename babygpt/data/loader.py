"""Load token files and serve random training batches.

A batch is a pair (x, y) of shape (batch_size, block_size). y is x shifted one token
to the left, so at every position the model learns to predict the next token.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from babygpt.data import shards


def load_split(path: Path) -> np.ndarray:
    """Memory-map a uint16 token file, so large datasets never have to fit in RAM."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_dataset(ds_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    """Return (train tokens, val tokens, metadata) for a prepared dataset folder.

    Works for single-file datasets (train.bin / val.bin) and sharded ones (Phase 3).
    """
    hint = (
        "Run the dataset's prepare step first, e.g. python -m babygpt.data.prepare_shakespeare "
        "or python -m babygpt.data.prepare_tokens"
    )
    if not (ds_dir / "meta.json").exists():
        raise FileNotFoundError(f"{ds_dir} has no meta.json. {hint}")
    meta = json.loads((ds_dir / "meta.json").read_text())
    if "shards" in meta:
        return (
            shards.load_split(ds_dir, meta, "train"),
            shards.load_split(ds_dir, meta, "val"),
            meta,
        )
    missing = [n for n in ("train.bin", "val.bin") if not (ds_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{ds_dir} is missing {missing}. {hint}")
    return load_split(ds_dir / "train.bin"), load_split(ds_dir / "val.bin"), meta


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows of ``block_size + 1`` tokens."""
    if len(data) <= block_size:
        raise ValueError(f"need more than {block_size} tokens, got {len(data)}")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator).tolist()
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in starts])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in starts]
    )
    device = torch.device(device)
    if device.type == "cuda":
        # Pinned memory lets the copy to the GPU overlap with compute.
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    return x.to(device), y.to(device)
