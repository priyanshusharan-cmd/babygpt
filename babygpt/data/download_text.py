"""Stream a sample of raw text from a Hugging Face dataset into a JSONL file.

Usage:
    python -m babygpt.data.download_text --dataset tinystories --mb 200
    python -m babygpt.data.download_text --dataset fineweb-edu --mb 300

Streaming means only the requested amount is downloaded, not the whole dataset.
Each line of the output is one document as a JSON string. Blank lines can't be used as
separators because documents contain blank lines themselves (paragraph breaks).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

DATASETS = {
    # name: (Hugging Face repo, config, text column)
    "tinystories": ("roneneldan/TinyStories", None, "text"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    # Wikipedia articles start with their title, so names and facts end up side by side.
    "wikipedia": ("wikimedia/wikipedia", "20231101.en", "text"),
    "simple-wikipedia": ("wikimedia/wikipedia", "20231101.simple", "text"),
    # High-quality data for the final "annealing" stage of pretraining (v1.5):
    # synthetic textbooks, stories and how-tos written for small models (SmolLM's corpus) ...
    "cosmopedia-v2": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text"),
    # ... and only the most educational FineWeb-Edu pages (classifier score 4 or 5 of 5).
    "fineweb-edu-hq": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    # v2 pretraining (new model, new tokenizer, so a fresh and larger FineWeb-Edu sample):
    "fineweb-edu-100bt": ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text"),
    "fineweb-edu-100bt-hq": ("HuggingFaceFW/fineweb-edu", "sample-100BT", "text"),
    # DCLM-baseline: Common Crawl filtered by a quality classifier, more varied than
    # FineWeb-Edu's textbook style (conversation, stories, how-tos).
    "dclm": ("mlfoundations/dclm-baseline-1.0-parquet", None, "text"),
    # Maths pages from Common Crawl, scored for step-by-step reasoning (3+ / 4+ of 5).
    "finemath-3plus": ("HuggingFaceTB/finemath", "finemath-3plus", "text"),
    "finemath-4plus": ("HuggingFaceTB/finemath", "finemath-4plus", "text"),
}
# Extra per-dataset row filters.
FILTERS = {
    "fineweb-edu-hq": lambda row: row.get("int_score", 0) >= 4,
    "fineweb-edu-100bt-hq": lambda row: row.get("int_score", 0) >= 4,
}


def write_jsonl(docs: Iterable[str], out: Path, max_bytes: int) -> tuple[int, int]:
    """Write documents until ``max_bytes`` of text is reached. Returns (text bytes, docs)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    written = n_docs = 0
    with out.open("w", encoding="utf-8") as f:
        for doc in docs:
            doc = doc.strip()
            if not doc:
                continue
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            written += len(doc.encode("utf-8"))
            n_docs += 1
            if written >= max_bytes:
                break
    return written, n_docs


def read_jsonl(path: Path) -> Iterator[str]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def stream_docs(
    name: str, min_chars: int = 0, part: tuple[int, int] | None = None
) -> Iterable[str]:
    """Stream documents, skipping any shorter than ``min_chars`` (e.g. Wikipedia stubs).

    ``part`` (i, n) reads only the i-th of n disjoint slices (0-based), so several Kaggle
    notebooks can each prepare different data at the same time.
    """
    from datasets import load_dataset  # imported here so tests don't need the data extra

    repo, config, column = DATASETS[name]
    ds = load_dataset(repo, config, split="train", streaming=True)
    rows: Iterable[dict] = ds
    if part is not None:
        i, n = part
        if ds.n_shards >= n:
            rows = ds.shard(num_shards=n, index=i)  # whole files: nothing extra downloaded
        else:
            rows = (row for j, row in enumerate(ds) if j % n == i)
    keep = FILTERS.get(name)
    for row in rows:
        if keep is not None and not keep(row):
            continue
        text = row[column]
        if len(text) < min_chars:
            continue
        title = row.get("title") if "wikipedia" in name else None
        yield f"{title}\n\n{text}" if title else text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download a text sample as JSONL.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--mb", type=float, default=200, help="how much text to keep")
    parser.add_argument("--out", help="default: data/text/<dataset>.jsonl")
    args = parser.parse_args(argv)

    out = Path(args.out or f"data/text/{args.dataset}.jsonl")
    written, n_docs = write_jsonl(stream_docs(args.dataset), out, int(args.mb * 1e6))
    print(f"wrote {written / 1e6:.1f} MB of text ({n_docs:,} documents) to {out}", flush=True)


if __name__ == "__main__":
    main()
    # The streaming client can leave background threads that keep the process alive.
    import os

    os._exit(0)
