"""Base-model benchmarks: is the model really getting better, not just its val loss?

Usage:
    python -m babygpt.eval.bench --ckpt out/v2.0/pretrain/best.pt --limit 500
    python -m babygpt.eval.bench --ckpt best.pt --history bench.csv   # one row per run

Tasks (zero-shot; the model scores each answer by its average per-token loss and picks
the least surprising one, like babygpt.eval.hellaswag):
    hellaswag      everyday common sense: the sensible end of a sentence   (random 25%)
    arc_easy       grade-school science questions                          (random ~25%)
    arc_challenge  the harder ARC questions                                (random ~25%)
    sciq           science exam questions with 4 options                   (random 25%)
    arithmetic     a + b, a - b, a x b with small numbers, answered by greedy generation
                   after three worked examples                             (random ~0%)

Question sets are downloaded once (Hugging Face) and cached as JSON lines in --data-dir.
A task that can't be loaded is skipped, so a missing dataset never fails a training run.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections.abc import Callable
from pathlib import Path

import torch

from babygpt.eval.hellaswag import load_examples as load_hellaswag
from babygpt.eval.hellaswag import predict, render
from babygpt.inference.sampling import generate
from babygpt.tokenizer.special import BOS

CHOICE_TASKS = ("hellaswag", "arc_easy", "arc_challenge", "sciq")
TASKS = (*CHOICE_TASKS, "arithmetic")
RANDOM = {"hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25, "sciq": 0.25,
          "arithmetic": 0.0}  # fmt: skip


def _arc(config: str) -> Callable[[], list[dict]]:
    def load() -> list[dict]:
        from datasets import load_dataset

        out = []
        for row in load_dataset("allenai/ai2_arc", config, split="test"):
            labels = list(row["choices"]["label"])
            if row["answerKey"] not in labels:
                continue
            out.append({
                "ctx": f"Question: {row['question']}\nAnswer:",
                "endings": list(row["choices"]["text"]),
                "label": labels.index(row["answerKey"]),
            })  # fmt: skip
        return out

    return load


def _sciq() -> list[dict]:
    from datasets import load_dataset

    out = []
    rng = random.Random(0)  # the correct answer's position is shuffled, but the same every time
    for row in load_dataset("allenai/sciq", split="test"):
        options = [row["correct_answer"], row["distractor1"], row["distractor2"],
                   row["distractor3"]]  # fmt: skip
        order = list(range(4))
        rng.shuffle(order)
        out.append({
            "ctx": f"{row['support'].strip()}\nQuestion: {row['question']}\nAnswer:".lstrip(),
            "endings": [options[i] for i in order],
            "label": order.index(0),
        })  # fmt: skip
    return out


LOADERS: dict[str, Callable[[], list[dict]]] = {
    "arc_easy": _arc("ARC-Easy"),
    "arc_challenge": _arc("ARC-Challenge"),
    "sciq": _sciq,
}


def load_task(task: str, data_dir: Path, limit: int | None) -> list[dict]:
    """A choice task's examples as {"ctx", "endings", "label"}, cached in data_dir."""
    if task == "hellaswag":
        examples = load_hellaswag(data_dir / "hellaswag_val.jsonl", limit)
    else:
        path = data_dir / f"{task}.jsonl"
        if not path.exists():
            rows = LOADERS[task]()
            if not rows:  # don't cache an empty download: try again next time
                raise ValueError(f"{task}: the download had no questions")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        lines = path.read_text().splitlines()[:limit]
        examples = [json.loads(line) for line in lines if line.strip()]
    if not examples:
        raise ValueError(f"{task}: no questions")
    return examples


def choice_accuracy(model, tok, examples: list[dict]) -> float:
    model.eval()
    right = sum(predict(model, *render(ex, tok)[:2]) == ex["label"] for ex in examples)
    return right / max(len(examples), 1)


SHOTS = "Question: What is 3 + 4?\nAnswer: 7\n\nQuestion: What is 9 - 5?\nAnswer: 4\n\n" \
        "Question: What is 6 * 2?\nAnswer: 12\n\n"  # fmt: skip


def arithmetic_problems(n: int, seed: int = 0) -> list[tuple[str, int]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        op = "+-*"[i % 3]
        a, b = (rng.randint(2, 12), rng.randint(2, 12)) if op == "*" else (
            rng.randint(10, 99), rng.randint(10, 99))  # fmt: skip
        if op == "-" and b > a:
            a, b = b, a
        answer = a + b if op == "+" else a - b if op == "-" else a * b
        out.append((f"Question: What is {a} {op} {b}?\nAnswer:", answer))
    return out


@torch.no_grad()
def arithmetic_accuracy(model, tok, n: int) -> float:
    model.eval()
    device = next(model.parameters()).device
    right = 0
    problems = arithmetic_problems(n)
    for prompt, answer in problems:
        ids = [tok.special_tokens[BOS], *tok.encode_ordinary(SHOTS + prompt)]
        x = torch.tensor([ids[-model.config.block_size + 8 :]], device=device)
        out = generate(model, x, 6, temperature=0.0)[0, x.shape[1] :].tolist()
        got = re.match(r"\s*(-?\d+)", tok.decode(out))
        right += bool(got) and int(got.group(1)) == answer
    return right / max(len(problems), 1)


RETRY_WAIT = 5.0  # seconds before the 2nd try; twice that before the 3rd


def _retry(load: Callable[[], list[dict]], tries: int = 3) -> list[dict]:
    """Downloads sometimes drop mid-way: try a couple more times before giving up."""
    for attempt in range(tries):
        try:
            return load()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(RETRY_WAIT * (attempt + 1))
    raise AssertionError("unreachable")


def evaluate(model, tok, tasks, data_dir: Path, limit: int | None, log=print) -> dict:
    """Accuracy per task; a task whose questions can't be loaded is left out."""
    results = {}
    for task in tasks:
        t0 = time.time()
        try:
            if task == "arithmetic":
                acc, n = arithmetic_accuracy(model, tok, limit or 300), limit or 300
            else:
                examples = _retry(lambda t=task: load_task(t, data_dir, limit))
                acc, n = choice_accuracy(model, tok, examples), len(examples)
        except Exception as e:  # no internet, dataset renamed, ...: skip, don't crash
            log(f"  {task:<14} skipped ({type(e).__name__}: {e})")
            continue
        results[task] = {"accuracy": round(acc, 4), "examples": n}
        log(f"  {task:<14} {acc:7.2%}  on {n:,} (random {RANDOM[task]:.0%}) "
            f"[{time.time() - t0:.0f}s]")  # fmt: skip
    return results


def append_history(path: Path, step: int, val_loss: float | None, results: dict) -> None:
    """One row per evaluated checkpoint, so the trend across runs is in one file."""
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "val_loss", *TASKS])
        val = "" if val_loss is None else f"{val_loss:.4f}"
        w.writerow([step, val, *(results.get(t, {}).get("accuracy", "") for t in TASKS)])


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Score a base checkpoint on benchmarks.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--limit", type=int, default=500, help="questions per task (0 = all)")
    parser.add_argument("--data-dir", default="data/bench")
    parser.add_argument("--out", help="JSON file for the results")
    parser.add_argument("--history", help="CSV to append one row of results to")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    tasks = [t for t in args.tasks.split(",") if t]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        parser.error(f"unknown tasks {sorted(unknown)}; choose from {TASKS}")
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    meta = ckpt.get("tokenizer") or {}
    if meta.get("tokenizer") != "bpe":
        print("benchmarks need a BPE-tokenized model: skipped")
        return
    step, val = ckpt.get("step", 0), ckpt.get("val_loss")
    print(f"benchmarks for {args.ckpt} (step {step}" + (f", val {val:.4f})" if val else ")"))
    results = evaluate(model, tokenizer_from_meta(meta), tasks, Path(args.data_dir),
                       args.limit or None)  # fmt: skip
    if args.out:
        Path(args.out).write_text(json.dumps({"step": step, "val_loss": val, **results},
                                             indent=2) + "\n")  # fmt: skip
    if args.history:
        append_history(Path(args.history), step, val, results)


if __name__ == "__main__":
    main()
