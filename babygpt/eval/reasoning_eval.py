"""Does thinking help? Accuracy on unseen maths problems, answered two ways.

Usage:
    python -m babygpt.eval.reasoning_eval --ckpt out/reason_42m/best.pt --n 200

The same problems (a fixed seed the training data never uses) are answered in "direct"
mode (just the answer) and "think" mode (worked steps first). Greedy decoding, so the
numbers are repeatable.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from babygpt.chat import reply
from babygpt.data.reasoning import (
    SYSTEM_DIRECT,
    SYSTEM_THINK,
    TASKS,
    extract_answer,
    make_problem,
)

EVAL_SEED = 999_999  # never used for training data


def run(model, tok, n_per_task: int = 50) -> dict:
    rng = random.Random(EVAL_SEED)
    problems = [make_problem(rng, task) for task in TASKS for _ in range(n_per_task)]
    correct: dict[str, dict[str, int]] = {"direct": defaultdict(int), "think": defaultdict(int)}
    examples = []
    for p in problems:
        for mode, system, budget in (("direct", SYSTEM_DIRECT, 24), ("think", SYSTEM_THINK, 320)):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": p.prompt},
            ]
            text, _ = reply(model, tok, messages, max_new_tokens=budget, temperature=0)
            ok = extract_answer(text) == p.answer
            correct[mode][p.task] += ok
            if len(examples) < 8 and mode == "think":
                examples.append(
                    {"prompt": p.prompt, "answer": p.answer, "reply": text, "correct": ok}
                )
    report = {"n_per_task": n_per_task, "examples": examples}
    for mode in ("direct", "think"):
        per_task = {t: correct[mode][t] / n_per_task for t in TASKS}
        report[mode] = {"overall": sum(per_task.values()) / len(TASKS), **per_task}
    return report


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Compare direct vs step-by-step accuracy.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--n", type=int, default=50, help="problems per task")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    report = run(model, tokenizer_from_meta(ckpt["tokenizer"]), args.n)
    print(f"{'task':<6} {'direct':>8} {'think':>8}")
    for key in ["overall", *TASKS]:
        print(f"{key:<6} {report['direct'][key]:>8.0%} {report['think'][key]:>8.0%}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
