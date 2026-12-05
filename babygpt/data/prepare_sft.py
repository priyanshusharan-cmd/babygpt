"""Tokenize chat conversations for fine-tuning.

Usage (on Colab):
    python -m babygpt.data.prepare_sft --tokenizer tokenizers/bpe32k.json \\
        --out data/sft --max-len 513 --max-convs 150000

Streams HuggingFaceTB/smol-smoltalk, a conversation dataset built for small models.
Writes per split: <split>_tokens.bin (uint16), <split>_mask.bin (uint8) and
<split>_offsets.npy, plus meta.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from babygpt.data.chat_format import render_conversation
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import END

SOURCES = [("HuggingFaceTB/smol-smoltalk", None), ("HuggingFaceTB/smoltalk", "all")]


def stream_conversations() -> Iterator[list[dict[str, Any]]]:
    from datasets import load_dataset

    last_error = None
    for repo, config in SOURCES:
        try:
            ds = load_dataset(repo, config, split="train", streaming=True)
            for row in ds:
                yield row["messages"]
            return
        except Exception as e:  # dataset renamed or unavailable: try the next source
            last_error = e
    raise RuntimeError(f"no chat dataset could be loaded: {last_error}")


def _is_val(messages: list[dict[str, Any]], val_percent: float) -> bool:
    key = json.dumps(messages, sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.sha1(key).digest()[:4], "big") % 10_000 < val_percent * 100


def prepare(
    conversations: Iterable[list[dict[str, Any]]],
    tok: BPETokenizer,
    out_dir: Path,
    max_len: int,
    max_convs: int | None = None,
    val_percent: float = 2.0,
    drop_truncated: bool = True,
) -> dict:
    """Tokenize conversations into train/val files.

    With ``drop_truncated`` (the default), a reply is never cut off: a conversation longer
    than ``max_len`` keeps its first complete turns, and is skipped only if even the first
    reply doesn't fit. A cut-off reply never reaches its <|end|>, so training on it teaches
    the model to ramble without stopping.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict[str, list]] = {
        s: {"ids": [], "mask": [], "lens": []} for s in ("train", "val")
    }
    kept = skipped = 0
    for messages in conversations:
        rendered = render_conversation(messages, tok, max_len, whole_turns=drop_truncated)
        if rendered is None:
            skipped += 1
            continue
        ids, mask = rendered
        d = data["val" if _is_val(messages, val_percent) else "train"]
        d["ids"].extend(ids)
        d["mask"].extend(mask)
        d["lens"].append(len(ids))
        kept += 1
        if max_convs and kept >= max_convs:
            break
    for split, d in data.items():
        np.array(d["ids"], dtype=np.uint16).tofile(out_dir / f"{split}_tokens.bin")
        np.array(d["mask"], dtype=np.uint8).tofile(out_dir / f"{split}_mask.bin")
        np.save(out_dir / f"{split}_offsets.npy", np.cumsum([0, *d["lens"]]).astype(np.int64))
    meta = {
        "tokenizer": "bpe",
        "bpe": tok.to_dict(),
        "fingerprint": tok.fingerprint(),
        "vocab_size": tok.vocab_size,
        "max_len": max_len,
        "conversations": {s: len(d["lens"]) for s, d in data.items()},
        "tokens": {s: len(d["ids"]) for s, d in data.items()},
        "skipped": skipped,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class ChatData:
    """Conversations of one split, served as padded (x, y) batches with ignored targets."""

    def __init__(self, ds_dir: Path, split: str, pad_id: int) -> None:
        ds_dir = Path(ds_dir)
        self.ids = np.fromfile(ds_dir / f"{split}_tokens.bin", dtype=np.uint16)
        self.mask = np.fromfile(ds_dir / f"{split}_mask.bin", dtype=np.uint8)
        self.offsets = np.load(ds_dir / f"{split}_offsets.npy")
        self.pad_id = pad_id
        if len(self) == 0:
            raise ValueError(f"{ds_dir} has no {split} conversations")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def batch(
        self,
        batch_size: int,
        block_size: int,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        picks = torch.randint(len(self), (batch_size,), generator=generator).tolist()
        # Pad only to the longest conversation in this batch, not the whole context: most
        # chats are far shorter than 2048 tokens, and padding is wasted compute. Padding
        # sits after the text and is masked out, so the result is the same.
        lengths = [min(self.offsets[i + 1] - self.offsets[i], block_size + 1) - 1 for i in picks]
        width = max(1, max(lengths))
        x = np.full((batch_size, width), self.pad_id, dtype=np.int64)
        y = np.full((batch_size, width), -100, dtype=np.int64)
        for row, i in enumerate(picks):
            a, b = self.offsets[i], min(self.offsets[i + 1], self.offsets[i] + block_size + 1)
            ids = self.ids[a:b].astype(np.int64)
            mask = self.mask[a:b]
            n = len(ids) - 1
            x[row, :n] = ids[:-1]
            y[row, :n] = np.where(mask[1:] == 1, ids[1:], -100)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def load_chat_data(ds_dir: Path) -> tuple[ChatData, ChatData, dict]:
    meta = json.loads((Path(ds_dir) / "meta.json").read_text())
    pad = meta["bpe"]["special_tokens"][END]
    return ChatData(ds_dir, "train", pad), ChatData(ds_dir, "val", pad), meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tokenize chat data for fine-tuning.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-len", type=int, default=513, help="block_size + 1")
    parser.add_argument("--max-convs", type=int, default=150_000)
    args = parser.parse_args(argv)
    tok = BPETokenizer.load(args.tokenizer)
    meta = prepare(stream_conversations(), tok, Path(args.out), args.max_len, args.max_convs)
    print(
        f"conversations {meta['conversations']} | tokens {meta['tokens']} -> {args.out}", flush=True
    )


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
