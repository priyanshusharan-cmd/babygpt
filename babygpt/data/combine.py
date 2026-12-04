"""Train on several prepared datasets as one, without copying any tokens.

    python -m babygpt.data.combine --parts /kaggle/input/a/v2_main_part1 \\
        /kaggle/input/b/v2_main_part2 --out data/v2_main

Each part is a sharded dataset folder made by prepare_tokens (on Kaggle, the outputs of
the data notebooks). The new folder holds only a meta.json listing every part's shard
files by absolute path, so it costs no disk space. All parts must share one tokenizer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from babygpt.data.shards import write_meta


def combine(parts: list[Path], out: Path) -> dict[str, Any]:
    if not parts:
        raise ValueError("no dataset parts given")
    metas = [json.loads((Path(p) / "meta.json").read_text()) for p in parts]
    first = metas[0]
    for p, m in zip(parts, metas, strict=True):
        if "shards" not in m:
            raise ValueError(f"{p} is not a sharded dataset (made by prepare_tokens)")
        if m.get("fingerprint") != first.get("fingerprint"):
            raise ValueError(
                f"{p} was tokenized with {m.get('fingerprint')!r}, "
                f"{parts[0]} with {first.get('fingerprint')!r}: they can't be combined"
            )
    shards = {
        split: [
            {**s, "file": str((Path(p) / s["file"]).resolve())}
            for p, m in zip(parts, metas, strict=True)
            for s in m["shards"][split]
        ]
        for split in ("train", "val")
    }
    meta = {
        **{k: v for k, v in first.items() if k not in ("shards", "documents", "total_tokens")},
        "documents": sum(m.get("documents", 0) for m in metas),
        "total_tokens": sum(m.get("total_tokens", 0) for m in metas),
        "parts": [str(Path(p).resolve()) for p in parts],
        "shards": shards,
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    write_meta(Path(out), meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Combine prepared datasets into one.")
    parser.add_argument("--parts", nargs="+", required=True, help="dataset folders")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    meta = combine([Path(p) for p in args.parts], Path(args.out))
    train = sum(s["tokens"] for s in meta["shards"]["train"])
    print(f"{len(args.parts)} parts -> {train:,} training tokens -> {args.out}")


if __name__ == "__main__":
    main()
