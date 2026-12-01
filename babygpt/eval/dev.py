"""Pick the better checkpoint on a held-out dev set (so the final test stays untouched).

    python -m babygpt.eval.dev --ckpts out/v1.5.0/sft/best.pt out/v1.5.0/dpo/best.pt \\
        --pick out/v1.5.0/chat/best.pt --out out/v1.5.0/evals/dev.json

Dev score = reading accuracy on SQuAD 2.0 *validation* questions (answer the question from
its paragraph, which is in the system prompt as in the chat app) + half the step-by-step
maths accuracy. Neither the training data nor the facts test uses these questions. The
winning checkpoint is copied to ``--pick``. This is how we keep DPO only if it helped.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def squad_dev(n: int, seed: int = 7) -> list[tuple[list[dict], str]]:
    from datasets import load_dataset

    from babygpt.data.identity import SYSTEM_PROMPT
    from babygpt.rag.context import trim, with_passage

    items = []
    ds = load_dataset("rajpurkar/squad_v2", split="validation", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=5_000):
        if len(items) >= n:
            break
        answers = row["answers"]["text"]
        passage = f"{row['title'].replace('_', ' ')}: {row['context']}"
        if answers and answers[0].lower() in trim(passage).lower():
            messages = [
                {"role": "system", "content": with_passage(SYSTEM_PROMPT, passage)},
                {"role": "user", "content": row["question"].strip()},
            ]
            items.append((messages, answers[0]))
    return items


def score(model, tok, qa: list[tuple[list[dict], str]], maths_n: int) -> dict:
    from babygpt.chat import reply
    from babygpt.eval import reasoning_eval

    right = 0
    for messages, answer in qa:
        text, _ = reply(model, tok, messages, 64, temperature=0)
        right += answer.lower() in text.lower() and "not sure" not in text.lower()
    reading = right / max(len(qa), 1)
    maths = reasoning_eval.run(model, tok, maths_n)["think"]["overall"] if maths_n else 0.0
    return {"reading": reading, "maths": maths, "score": reading + 0.5 * maths}


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Pick the best checkpoint on a dev set.")
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--pick", required=True, help="copy the winner here")
    parser.add_argument("--out", default=None)
    parser.add_argument("--n", type=int, default=300, help="SQuAD dev questions")
    parser.add_argument("--maths", type=int, default=20, help="maths problems per task")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    qa = squad_dev(args.n)
    results = {}
    for ckpt in args.ckpts:
        if not Path(ckpt).exists():
            print(f"skipping {ckpt}: not found", flush=True)
            continue
        model, meta = load_model(ckpt, device)
        results[ckpt] = score(model, tokenizer_from_meta(meta["tokenizer"]), qa, args.maths)
        r = results[ckpt]
        line = f"reading {r['reading']:.0%} | maths {r['maths']:.0%} | score {r['score']:.3f}"
        print(f"{ckpt}: {line}", flush=True)
    best = max(results, key=lambda c: results[c]["score"])
    Path(args.pick).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, args.pick)
    print(f"picked {best} -> {args.pick}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"results": results, "picked": best}, indent=2))


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
