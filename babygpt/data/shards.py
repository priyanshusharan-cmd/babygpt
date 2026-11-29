"""Token shards: big token datasets split into fixed-size uint16 files.

Layout of a sharded dataset folder:
    train_00000.bin, train_00001.bin, ...   uint16 token ids
    val_00000.bin, ...
    meta.json   vocab size, tokenizer (with fingerprint), and token counts per shard

``ShardedTokens`` makes all shards of a split look like one long array, so the same
``get_batch`` works for a 1 MB Shakespeare file and for billions of tokens of web text.
"""

from __future__ import annotations

import bisect
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

UINT16_LIMIT = 2**16


class ShardWriter:
    """Buffers token ids and writes a new shard file every ``shard_size`` tokens."""

    def __init__(self, out_dir: Path, split: str, shard_size: int = 100_000_000) -> None:
        self.out_dir, self.split, self.shard_size = Path(out_dir), split, shard_size
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.buffer = np.empty(shard_size, dtype=np.uint16)
        self.filled = 0
        self.shards: list[dict[str, Any]] = []

    def add(self, ids: Iterable[int] | np.ndarray) -> None:
        arr = np.asarray(ids, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= UINT16_LIMIT):
            raise ValueError(f"token id {int(arr.max())} does not fit in uint16 (max 65,535)")
        arr = arr.astype(np.uint16)
        while arr.size:
            take = min(arr.size, self.shard_size - self.filled)
            self.buffer[self.filled : self.filled + take] = arr[:take]
            self.filled += take
            arr = arr[take:]
            if self.filled == self.shard_size:
                self._flush()

    def _flush(self) -> None:
        if self.filled == 0:
            return
        name = f"{self.split}_{len(self.shards):05d}.bin"
        self.buffer[: self.filled].tofile(self.out_dir / name)
        self.shards.append({"file": name, "tokens": int(self.filled)})
        self.filled = 0

    def close(self) -> list[dict[str, Any]]:
        self._flush()
        return self.shards


class ShardedTokens:
    """Read-only view over a split's shards that slices like one long array."""

    def __init__(self, paths: list[Path]) -> None:
        if not paths:
            raise ValueError("no shard files given")
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.starts = [0]
        for a in self.arrays:
            self.starts.append(self.starts[-1] + len(a))

    def __len__(self) -> int:
        return self.starts[-1]

    def __getitem__(self, key: slice) -> np.ndarray:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("ShardedTokens only supports contiguous slices")
        start, stop, _ = key.indices(len(self))
        parts = []
        pos = start
        while pos < stop:
            shard = bisect.bisect_right(self.starts, pos) - 1
            local = pos - self.starts[shard]
            take = min(stop - pos, len(self.arrays[shard]) - local)
            parts.append(self.arrays[shard][local : local + take])
            pos += take
        return np.concatenate(parts) if len(parts) != 1 else np.asarray(parts[0])


def write_meta(out_dir: Path, meta: dict[str, Any]) -> None:
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=2))


def load_split(ds_dir: Path, meta: dict[str, Any], split: str) -> ShardedTokens:
    files = [Path(ds_dir) / s["file"] for s in meta["shards"][split]]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{ds_dir} is missing shard files {missing}")
    return ShardedTokens(files)


def check_tokenizer(meta: dict[str, Any], fingerprint: str) -> None:
    """Fail loudly if a dataset was tokenized with a different tokenizer."""
    if meta.get("fingerprint") != fingerprint:
        raise ValueError(
            f"dataset was tokenized with tokenizer {meta.get('fingerprint')!r}, "
            f"but this tokenizer is {fingerprint!r}. Re-run the prepare step."
        )
