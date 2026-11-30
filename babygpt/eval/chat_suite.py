"""Run fixed chat prompts through a model and score the replies automatically.

Usage:
    python -m babygpt.eval.chat_suite --ckpt out/sft_42m/best.pt --out evals/results/sft_42m.json

Automatic checks (the build plan's targets):
- stop rate: replies that end with <|end|> before the length limit (target >= 95%)
- leak rate: replies containing special-token text like "<|user|>" (target 0%)
Replies are saved so you can also rate them 1-5 by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from babygpt.chat import reply

PROMPTS_FILE = Path(__file__).resolve().parents[2] / "evals" / "chat_prompts.jsonl"


def load_prompts(path: Path = PROMPTS_FILE) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_suite(model, tok, prompts: list[dict], max_new_tokens: int = 200, searcher=None) -> dict:
    torch.manual_seed(0)
    results = []
    for p in prompts:
        from babygpt.data.identity import SYSTEM_PROMPT

        messages = p.get("messages") or [{"role": "user", "content": p["prompt"]}]
        answer, stopped = reply(
            model,
            tok,
            [{"role": "system", "content": SYSTEM_PROMPT}, *messages],  # as in the chat app
            max_new_tokens + (160 if searcher else 0),  # room for an inserted passage
            temperature=0.4,
            repetition_penalty=1.1,
            searcher=searcher,
        )
        results.append(
            {
                "category": p.get("category", ""),
                "prompt": messages[-1]["content"],
                "reply": answer,
                "stopped": stopped,
                "leaked": "<|" in answer,
                "words": len(answer.split()),
            }
        )
    n = max(len(results), 1)
    return {
        "stop_rate": sum(r["stopped"] for r in results) / n,
        "leak_rate": sum(r["leaked"] for r in results) / n,
        "avg_words": sum(r["words"] for r in results) / n,
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Score a chat model on fixed prompts.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--index", default=None, help="Wikipedia search index (search on)")
    args = parser.parse_args(argv)
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    searcher = None
    if args.index:
        from babygpt.rag.index import WikiSearch

        searcher = WikiSearch.load(args.index)
    report = run_suite(
        model, tokenizer_from_meta(ckpt["tokenizer"]), load_prompts(), searcher=searcher
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(
        f"stop rate {report['stop_rate']:.0%} | leak rate {report['leak_rate']:.0%} | "
        f"avg {report['avg_words']:.0f} words -> {args.out}"
    )


if __name__ == "__main__":
    main()
