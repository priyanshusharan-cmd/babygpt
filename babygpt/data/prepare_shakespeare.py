"""Download TinyShakespeare (~1.1 MB) and write character-level train/val token files.

Usage:
    python -m babygpt.data.prepare_shakespeare

Writes to data/shakespeare_char/: input.txt, train.bin, val.bin (uint16 token ids)
and meta.json (the vocabulary and token counts).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

from babygpt.tokenizer.char import CharTokenizer

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def build_splits(
    text: str, train_frac: float = 0.9
) -> tuple[CharTokenizer, np.ndarray, np.ndarray]:
    """Fit the tokenizer on all text, then split the first 90% for training."""
    tok = CharTokenizer.fit(text)
    if tok.vocab_size >= 2**16:
        raise ValueError(f"vocab of {tok.vocab_size} does not fit in uint16")
    n = int(len(text) * train_frac)
    train_ids = np.array(tok.encode(text[:n]), dtype=np.uint16)
    val_ids = np.array(tok.encode(text[n:]), dtype=np.uint16)
    return tok, train_ids, val_ids


def prepare(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "input.txt"
    if not raw.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, raw)
    text = raw.read_text(encoding="utf-8")

    tok, train_ids, val_ids = build_splits(text)
    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")
    meta = {**tok.to_dict(), "train_tokens": len(train_ids), "val_tokens": len(val_ids)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="data/shakespeare_char")
    args = parser.parse_args(argv)
    meta = prepare(Path(args.out_dir))
    print(
        f"vocab {meta['vocab_size']} chars | train {meta['train_tokens']:,} tokens | "
        f"val {meta['val_tokens']:,} tokens -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
