"""Training conversations that teach BabyGPT to look things up instead of guessing.

A reply that uses search looks like:
    <search>capital of Japan</search><context>Tokyo: Tokyo is the capital ...</context>Tokyo.
At chat time the engine runs the search and inserts the <context> block itself; in training
the passage is already there, so the model learns to read it and answer from it.

Sources:
- SQuAD 2.0: real questions about Wikipedia paragraphs. Answerable ones teach answering from
  the passage; unanswerable ones teach "I couldn't find it" instead of guessing.
- Trivia questions (known_qa.py): if the base model already knows the answer, a short
  direct answer; otherwise we search our own index, and if the passage contains the answer
  we train answering from it, else "I couldn't find it".
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from babygpt.inference.tools import SEARCH_CLOSE, SEARCH_OPEN, context_block

ANSWER_TEMPLATES = ["{a}.", "It's {a}.", "According to what I found, {a}.", "{a}."]
NOT_FOUND_REPLIES = [
    "I looked it up but couldn't find the answer, so I'm not sure.",
    "I couldn't find that, so I'd rather not guess.",
    "My search didn't turn up the answer, so I'm not sure.",
]


def _clean_answer(a: str) -> str:
    return a.strip().rstrip(".")


def search_reply(query: str, passage: str | None, answer: str) -> str:
    return f"{SEARCH_OPEN}{query}{SEARCH_CLOSE}{context_block(passage)}{answer}"


def in_passage(answer: str, passage: str | None) -> bool:
    """Is the answer inside the part of the passage the model will actually see?"""
    if not passage:
        return False
    return _clean_answer(answer).lower() in context_block(passage).lower()


def answered(rng: random.Random, answer: str) -> str:
    return rng.choice(ANSWER_TEMPLATES).format(a=_clean_answer(answer))


def squad_conversations(n: int, seed: int = 0) -> Iterator[list[dict[str, Any]]]:
    """Up to ``n`` SQuAD 2.0 chats: ~85% answerable from the passage, ~15% not found."""
    from datasets import load_dataset

    rng = random.Random(seed)
    made = 0
    ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=20_000):  # rows come grouped by article
        if made >= n:
            return
        title = row["title"].replace("_", " ")
        passage = f"{title}: {row['context']}"
        question = row["question"].strip()
        answers = row["answers"]["text"]
        if answers:
            if not in_passage(answers[0], passage):
                continue  # the answer falls outside the trimmed passage
            reply = search_reply(question, passage, answered(rng, answers[0]))
        else:
            if rng.random() > 0.35:  # keep unanswerable ones to ~15% of the total
                continue
            reply = search_reply(question, passage, rng.choice(NOT_FOUND_REPLIES))
        made += 1
        yield [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]


def trivia_conversations(
    known_path: str | Path, searcher, seed: int = 0, not_found_rate: float = 0.2
) -> Iterator[list[dict[str, Any]]]:
    """Known questions -> short direct answers; unknown -> search (answer or not found)."""
    rng = random.Random(seed)
    rows = [json.loads(line) for line in Path(known_path).read_text().splitlines() if line]
    unknown = [r for r in rows if not r["known"]]
    passages = searcher.search_many([r["question"] for r in unknown], k=1) if unknown else []
    found = {id(r): (p[0] if p else None) for r, p in zip(unknown, passages, strict=True)}
    for r in rows:
        q, a = r["question"], r["answer"]
        if r["known"]:
            reply = answered(rng, a)
        else:
            passage = found[id(r)]
            if in_passage(a, passage):
                reply = search_reply(q, passage, answered(rng, a))
            elif rng.random() < not_found_rate:
                reply = search_reply(q, passage, rng.choice(NOT_FOUND_REPLIES))
            else:
                continue
        yield [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
