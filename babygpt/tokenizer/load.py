"""Rebuild the right tokenizer from a dataset's or checkpoint's metadata."""

from __future__ import annotations

from typing import Any

from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.char import CharTokenizer
from babygpt.tokenizer.special import BOS


def tokenizer_from_meta(meta: dict[str, Any]) -> CharTokenizer | BPETokenizer:
    kind = meta.get("tokenizer")
    if kind == "char":
        return CharTokenizer.from_dict(meta)
    if kind == "bpe":
        return BPETokenizer.from_dict(meta["bpe"])
    raise ValueError(f"unknown tokenizer type {kind!r}")


def start_ids(tokenizer: CharTokenizer | BPETokenizer, prompt: str) -> list[int]:
    """Token ids to start generation from: BPE models begin with <|bos|>, like their data."""
    if isinstance(tokenizer, BPETokenizer):
        return [tokenizer.special_tokens[BOS], *tokenizer.encode(prompt)]
    return tokenizer.encode(prompt or "\n")
