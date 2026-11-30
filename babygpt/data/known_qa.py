"""Which factual questions does the base model actually know? (the v1.2.1 fix)

v1.2.0's chat model learned to answer every trivia question with a short, confident name,
even ones it had no way of knowing, so it made answers up. Here each question is checked
against the base model first: does it produce the right answer by itself (greedy decoding)?

    python -m babygpt.data.known_qa --ckpt out/v1.2.0/base.pt --n 60000 --out data/known_qa.jsonl

Fine-tuning then trains a short direct answer only for questions the model knows, and
teaches it to look the rest up (or say it isn't sure), so it stops guessing.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import torch

from babygpt.data.factual_qa import _answer, _nq, _question, _trivia, keep


def qa_pairs(n: int) -> list[tuple[str, str]]:
    """Up to ``n`` (question, answer) pairs, alternating Natural Questions and TriviaQA."""
    sources = [iter(_nq()), iter(_trivia())]
    out: list[tuple[str, str]] = []
    turn = 0
    while sources and len(out) < n:
        src = sources[turn % len(sources)]
        turn += 1
        try:
            q, a = next(src)
        except StopIteration:
            sources.remove(src)
            continue
        if keep(q, a):
            out.append((_question(q), a.strip()))
    return out


@torch.no_grad()
def knows(model, tok, pairs: Iterable[tuple[str, str]], batch_size: int = 64) -> list[bool]:
    """True where the model's greedy continuation of "Question: q\\nAnswer:" is exactly a.

    Teacher forcing makes this one batched forward pass: greedy decoding produces the
    answer exactly when the most likely token at every answer position is the answer's
    own token, so we check that instead of generating token by token.
    """
    from babygpt.tokenizer.special import BOS

    model.eval()
    device = next(model.parameters()).device
    block = model.config.block_size
    bos = tok.special_tokens[BOS]
    rows = []
    for q, a in pairs:
        prompt = [bos, *tok.encode_ordinary(f"Question: {q}\nAnswer:")]
        answer = tok.encode_ordinary(" " + a)
        rows.append((prompt[-(block - len(answer)) :], answer))
    results: list[bool] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        width = max(len(p) + len(a) for p, a in chunk)
        x = torch.zeros(len(chunk), width, dtype=torch.long)
        for r, (p, a) in enumerate(chunk):
            seq = p + a
            x[r, : len(seq)] = torch.tensor(seq)
        logits, _ = model(x.to(device))
        guesses = logits.argmax(-1).cpu()
        for r, (p, a) in enumerate(chunk):
            start = len(p) - 1  # the prediction for the first answer token
            predicted = guesses[r, start : start + len(a)].tolist()
            results.append(predicted == a)
    return results


def main(argv: list[str] | None = None) -> None:
    from babygpt.sample import load_model
    from babygpt.tokenizer.load import tokenizer_from_meta
    from babygpt.utils import pick_device

    parser = argparse.ArgumentParser(description="Mark which factual questions a model knows.")
    parser.add_argument("--ckpt", required=True, help="base model checkpoint")
    parser.add_argument("--n", type=int, default=60_000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    model, ckpt = load_model(args.ckpt, pick_device(args.device))
    pairs = qa_pairs(args.n)
    known = knows(model, tokenizer_from_meta(ckpt["tokenizer"]), pairs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as f:
        for (q, a), k in zip(pairs, known, strict=True):
            f.write(json.dumps({"question": q, "answer": _answer(a), "known": k}) + "\n")
    print(
        f"{sum(known):,} of {len(pairs):,} questions known by the base model -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
