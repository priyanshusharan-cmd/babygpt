"""Train a BPE vocabulary on text files and report how well it compresses.

Usage:
    python -m babygpt.tokenizer.train --input data/text/tinystories.jsonl \\
        --vocab 8192 --out tokenizers/bpe8k.json

The last 5% of the text is held out to measure bytes per token (higher = better
compression = more text fits in the model's context).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from babygpt.tokenizer.bpe import DIGIT_SPLIT_PATTERN, GPT4_SPLIT_PATTERN, BPETokenizer


def bytes_per_token(text: str, n_tokens: int) -> float:
    return len(text.encode("utf-8")) / max(n_tokens, 1)


def read_inputs(paths: list[str], max_bytes: int) -> str:
    parts, total = [], 0
    for p in paths:
        if Path(p).suffix == ".jsonl":
            from babygpt.data.download_text import read_jsonl

            text = "\n\n".join(read_jsonl(Path(p)))
        else:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
        parts.append(text)
        total += len(text)
        if total >= max_bytes:
            break
    return "".join(parts)[:max_bytes]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input", nargs="+", required=True, help="one or more text files")
    parser.add_argument("--vocab", type=int, required=True, help="total vocab size")
    parser.add_argument("--out", required=True, help="where to save the tokenizer JSON")
    parser.add_argument("--max-mb", type=float, default=100, help="cap on training text")
    parser.add_argument("--holdout", type=float, default=0.05, help="fraction held out")
    parser.add_argument(
        "--digits",
        choices=["grouped", "single"],
        default="grouped",
        help="numbers in chunks of up to 3 digits (v1) or one token per digit (v2)",
    )
    args = parser.parse_args(argv)

    text = read_inputs(args.input, int(args.max_mb * 1e6))
    split = int(len(text) * (1 - args.holdout))
    train_text, heldout = text[:split], text[split:]
    print(f"training on {len(train_text) / 1e6:.1f}M characters, vocab {args.vocab:,}")

    t0 = time.time()
    pattern = DIGIT_SPLIT_PATTERN if args.digits == "single" else GPT4_SPLIT_PATTERN
    tok = BPETokenizer.train(train_text, args.vocab, pattern=pattern)
    print(f"learned {len(tok.merges):,} merges in {time.time() - t0:.1f}s")
    tok.save(args.out)
    print(f"saved {args.out} (vocab {tok.vocab_size:,}, fingerprint {tok.fingerprint()})")

    ours = bytes_per_token(heldout, len(tok.encode(heldout)))
    print(f"held-out compression: {ours:.2f} bytes/token")
    try:
        import tiktoken

        gpt2 = tiktoken.get_encoding("gpt2")
        theirs = bytes_per_token(heldout, len(gpt2.encode_ordinary(heldout)))
        print(f"GPT-2 tokenizer (50,257 vocab):  {theirs:.2f} bytes/token")
    except ImportError:
        print("(install the 'data' extra to compare with the GPT-2 tokenizer)")

    longest = sorted(range(256, 256 + len(tok.merges)), key=lambda i: -len(tok.token_bytes(i)))
    shown = [tok.token_bytes(i).decode("utf-8", errors="replace") for i in longest[:15]]
    print("longest tokens:", ", ".join(repr(s) for s in shown))


if __name__ == "__main__":
    main()
