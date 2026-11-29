"""HellaSwag: pick the most sensible ending for a sentence, out of 4.

Usage:
    python -m babygpt.eval.hellaswag --ckpt out/42m/best.pt            # full val set (10,042)
    python -m babygpt.eval.hellaswag --ckpt out/42m/best.pt --limit 500

For each example the model scores the 4 endings by their average per-token loss (how
surprised it is), and the least surprising ending is its answer. Random guessing gets
25%; OpenAI's GPT-2 small (124M) gets about 29%.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import BOS

URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"


def render(example: dict, tok: BPETokenizer) -> tuple[list[list[int]], list[list[int]], int]:
    """Return token rows (context + ending) and masks marking the ending tokens."""
    ctx = [tok.special_tokens[BOS], *tok.encode_ordinary(example["ctx"])]
    rows, masks = [], []
    for ending in example["endings"]:
        end = tok.encode_ordinary(" " + ending)
        rows.append(ctx + end)
        masks.append([0] * len(ctx) + [1] * len(end))
    return rows, masks, int(example["label"])


@torch.no_grad()
def predict(model, rows: list[list[int]], masks: list[list[int]]) -> int:
    """Index of the ending with the lowest average loss."""
    device = next(model.parameters()).device
    block = model.config.block_size
    rows = [r[-block:] for r in rows]  # keep the end: that's where the endings are
    masks = [m[-block:] for m in masks]
    width = max(len(r) for r in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    m = torch.zeros(len(rows), width)
    for i, (r, mk) in enumerate(zip(rows, masks, strict=True)):
        x[i, : len(r)] = torch.tensor(r)
        m[i, : len(mk)] = torch.tensor(mk, dtype=torch.float)
    x, m = x.to(device), m.to(device)
    logits, _ = model(x)
    losses = F.cross_entropy(logits[:, :-1].transpose(1, 2).float(), x[:, 1:], reduction="none")
    m = m[:, 1:]
    avg = (losses * m).sum(1) / m.sum(1).clamp(min=1)
    return int(avg.argmin())


def evaluate(model, tok: BPETokenizer, examples: list[dict]) -> float:
    model.eval()
    correct = 0
    for ex in examples:
        rows, masks, label = render(ex, tok)
        correct += predict(model, rows, masks) == label
    return correct / max(len(examples), 1)


def _download(path: Path) -> None:
    """Fetch the validation set: the original GitHub file, else its Hugging Face mirror."""
    try:
        urllib.request.urlretrieve(URL, path)
        return
    except Exception:  # the GitHub copy has been removed: use the Hugging Face mirror
        pass
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="validation")
    with path.open("w") as f:
        for row in ds:
            ex = {"ctx": row["ctx"], "endings": row["endings"], "label": int(row["label"])}
            f.write(json.dumps(ex) + "\n")


def load_examples(path: Path, limit: int | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _download(path)
    lines = path.read_text().splitlines()[:limit]
    return [json.loads(line) for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on HellaSwag.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="data/hellaswag_val.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="optional JSON file for the result")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    examples = load_examples(Path(args.data), args.limit)
    acc = evaluate(model, tokenizer_from_meta(ckpt["tokenizer"]), examples)
    print(
        f"HellaSwag accuracy {acc:.2%} on {len(examples):,} examples (random 25%, GPT-2 small ~29%)"
    )
    if args.out:
        Path(args.out).write_text(json.dumps({"accuracy": acc, "examples": len(examples)}))


if __name__ == "__main__":
    main()
