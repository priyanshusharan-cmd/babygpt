"""Tokenize text into train/val shards with a trained BPE tokenizer.

Usage:
    # from a local JSONL file made by download_text (or a .txt with blank-line separators)
    python -m babygpt.data.prepare_tokens --input data/text/tinystories.jsonl \\
        --tokenizer tokenizers/bpe8k.json --out data/tinystories

    # streamed straight from Hugging Face (run this on Colab, not a laptop)
    python -m babygpt.data.prepare_tokens --dataset fineweb-edu --max-tokens 3e9 \\
        --tokenizer tokenizers/bpe32k.json --out data/fineweb_edu
    # a blend, by share of text, skipping FineWeb-Edu documents an earlier run used:
    python -m babygpt.data.prepare_tokens \\
        --dataset wikipedia:0.5,fineweb-edu:0.4,simple-wikipedia*2:0.1 --skip fineweb-edu=1000000 \\
        --min-chars wikipedia=2000 \\
        --max-tokens 1e9 --tokenizer tokenizers/bpe32k.json --out data/mix

Every document starts with <|bos|>. A document goes to val if its hash says so, so
the same document can never be in both splits, and the split is the same on every run.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path

from babygpt.data.shards import ShardWriter, write_meta
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import BOS

_TOKENIZER: BPETokenizer | None = None


def is_val(doc: str, val_percent: float) -> bool:
    """Deterministic split: the first 4 bytes of the document's hash pick its side."""
    h = int.from_bytes(hashlib.sha1(doc.encode("utf-8")).digest()[:4], "big")
    return h % 10_000 < val_percent * 100


def iter_docs(path: Path) -> Iterator[str]:
    """Documents from a .jsonl file (one JSON string per line) or a plain .txt file."""
    if Path(path).suffix == ".jsonl":
        from babygpt.data.download_text import read_jsonl

        yield from read_jsonl(path)
    else:
        yield from iter_text_docs(path)


def iter_text_docs(path: Path) -> Iterator[str]:
    """Yield documents from a text file where documents are separated by blank lines."""
    buf: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                buf.append(line)
            elif buf:
                yield "".join(buf).strip()
                buf = []
    if buf:
        yield "".join(buf).strip()


def _init_worker(tokenizer_path: str) -> None:
    global _TOKENIZER
    _TOKENIZER = BPETokenizer.load(tokenizer_path)


def _encode(doc: str) -> tuple[str, list[int]]:
    assert _TOKENIZER is not None
    return doc, [_TOKENIZER.special_tokens[BOS], *_TOKENIZER.encode_ordinary(doc)]


def prepare(
    docs: Iterable[str],
    tokenizer_path: Path,
    out_dir: Path,
    val_percent: float = 0.5,
    shard_size: int = 100_000_000,
    max_tokens: int | None = None,
    workers: int = 4,
) -> dict:
    tok = BPETokenizer.load(tokenizer_path)
    writers = {s: ShardWriter(out_dir, s, shard_size) for s in ("train", "val")}
    total = n_docs = 0
    t0 = time.time()

    def handle(doc: str, ids: list[int]) -> bool:
        nonlocal total, n_docs
        writers["val" if is_val(doc, val_percent) else "train"].add(ids)
        total += len(ids)
        n_docs += 1
        if n_docs % 50_000 == 0:
            print(
                f"  {n_docs:,} docs | {total / 1e6:.1f}M tokens | {time.time() - t0:.0f}s",
                flush=True,
            )
        return max_tokens is not None and total >= max_tokens

    if workers > 1:
        with Pool(workers, initializer=_init_worker, initargs=(str(tokenizer_path),)) as pool:
            for doc, ids in pool.imap(_encode, docs, chunksize=64):  # imap keeps doc order
                if handle(doc, ids):
                    pool.terminate()
                    break
    else:
        _init_worker(str(tokenizer_path))
        for doc in docs:
            if handle(*_encode(doc)):
                break

    meta = {
        "tokenizer": "bpe",
        "bpe": tok.to_dict(),
        "fingerprint": tok.fingerprint(),
        "vocab_size": tok.vocab_size,
        "documents": n_docs,
        "total_tokens": total,
        "val_percent": val_percent,
        "shards": {s: w.close() for s, w in writers.items()},
    }
    write_meta(out_dir, meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tokenize text into train/val shards.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help=".jsonl file, or .txt with blank lines between documents")
    src.add_argument(
        "--dataset",
        help="Hugging Face dataset, e.g. fineweb-edu, or a blend: wikipedia:0.5,fineweb-edu:0.5",
    )
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--val-percent", type=float, default=0.5)
    parser.add_argument("--shard-size", type=float, default=1e8)
    parser.add_argument("--max-tokens", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-docs", type=int, default=0, help="skip documents already used")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="NAME=N",
        help="skip the first N documents of one dataset in a blend (repeatable)",
    )
    parser.add_argument(
        "--part",
        metavar="I/N",
        help="read only part I of N disjoint slices of every streamed dataset, e.g. 2/3",
    )
    parser.add_argument(
        "--min-chars",
        action="append",
        default=[],
        metavar="NAME=N",
        help="drop documents shorter than N characters, e.g. wikipedia=2000 (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.input:
        docs: Iterable[str] = iter_docs(Path(args.input))
    else:
        from itertools import islice

        from babygpt.data.download_text import stream_docs
        from babygpt.data.mix import mix_by_chars, parse_mix

        def per_source(pairs: list[str]) -> dict[str, int]:
            return {k: int(float(v)) for k, v in (p.split("=") for p in pairs)}

        skips, min_chars = per_source(args.skip), per_source(args.min_chars)
        part = {}
        if args.part:
            i, n = (int(v) for v in args.part.split("/"))
            if not 1 <= i <= n:
                parser.error(f"--part must be I/N with 1 <= I <= N, got {args.part}")
            part = {"part": (i - 1, n)}

        def read(src) -> Iterator[str]:
            for _ in range(src.epochs):  # a fresh stream per pass, same documents each time
                docs = stream_docs(src.name, min_chars.get(src.name, 0), **part)
                yield from islice(docs, skips.get(src.name, 0), None)

        streams = [(read(src), src.weight) for src in parse_mix(args.dataset)]
        docs = streams[0][0] if len(streams) == 1 else mix_by_chars(streams)
    if args.skip_docs:
        from itertools import islice

        docs = islice(docs, args.skip_docs, None)
    meta = prepare(
        docs,
        Path(args.tokenizer),
        Path(args.out),
        val_percent=args.val_percent,
        shard_size=int(args.shard_size),
        max_tokens=int(args.max_tokens) if args.max_tokens else None,
        workers=args.workers,
    )
    tr = sum(s["tokens"] for s in meta["shards"]["train"])
    va = sum(s["tokens"] for s in meta["shards"]["val"])
    print(
        f"{meta['documents']:,} docs -> train {tr:,} tokens ({len(meta['shards']['train'])} "
        f"shards), val {va:,} tokens -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
