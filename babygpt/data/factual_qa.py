"""Short-answer factual questions for chat fine-tuning.

Pretraining puts facts into the model; these teach it to answer a question with the
fact, short and direct, instead of rambling. Sources (both open licences):
- Natural Questions (open): real Google search questions with short Wikipedia answers
- TriviaQA: trivia questions with a canonical answer

Questions about the facts test's subjects are dropped, so the test stays fair.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

from babygpt.eval.facts import SUBJECTS

MAX_ANSWER_CHARS = 60  # long "answers" are usually lists or explanations, not facts


def _question(text: str) -> str:
    text = text.strip()
    text = text[0].upper() + text[1:]
    return text if text.endswith("?") else text + "?"


def _answer(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def _nq() -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    for row in load_dataset("google-research-datasets/nq_open", split="train", streaming=True):
        if row["answer"]:
            yield row["question"], row["answer"][0]


def _trivia() -> Iterator[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train", streaming=True)
    for row in ds:
        yield row["question"], row["answer"]["value"]


def keep(question: str, answer: str) -> bool:
    q = question.lower()
    return 0 < len(answer) <= MAX_ANSWER_CHARS and not any(s.lower() in q for s in SUBJECTS)


def conversations(pairs: Iterator[tuple[str, str]]) -> Iterator[list[dict[str, Any]]]:
    for q, a in pairs:
        if keep(q, a):
            yield [
                {"role": "user", "content": _question(q)},
                {"role": "assistant", "content": _answer(a)},
            ]


def iter_conversations(n: int, seed: int = 0) -> Iterator[list[dict[str, Any]]]:
    """Up to ``n`` conversations, alternating the two sources at random."""
    rng = random.Random(seed)
    sources = [conversations(_nq()), conversations(_trivia())]
    out = 0
    while sources and out < n:
        src = rng.choice(sources)
        try:
            yield next(src)
            out += 1
        except StopIteration:
            sources.remove(src)
