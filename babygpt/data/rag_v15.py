"""v1.5 fine-tuning data: answer from a passage when it helps, and hold real conversations.

Context-first (see babygpt/rag/context.py): the passage sits in the system prompt, before
the question. Following RAFT, the model sees three cases:
- the passage contains the answer -> answer with the *evidence sentence* copied from it
  ("It was painted in oil by Leonardo da Vinci."), which is easy for a small model and
  keeps the answer grounded;
- the passage is unrelated (a distractor) -> ignore it and answer from memory;
- the answer isn't there and it doesn't know -> say so.

Plus multi-turn chats that mix topics (so one canned reply doesn't take over the rest of
a conversation) and simple everyday conversations written for small models.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from typing import Any

from babygpt.data.identity import SYSTEM_PROMPT
from babygpt.rag.context import trim, with_passage

Chat = list[dict[str, Any]]
MAX_EVIDENCE_WORDS = 45
NOT_SURE = [
    "I'm not sure. The passage I have doesn't say.",
    "The passage doesn't mention that, and I don't know it, sorry.",
    "I don't know that one, and the passage doesn't say.",
]


def _clean(a: str) -> str:
    return a.strip().rstrip(".")


def evidence_sentence(passage: str, answer: str) -> str | None:
    """The sentence of the (trimmed) passage that contains the answer, if short enough."""
    body = trim(passage)
    if ":" in body.split(".")[0]:
        body = body.split(":", 1)[1]  # drop the "Title:" prefix
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        if _clean(answer).lower() in sentence.lower():
            s = sentence.strip().rstrip(" .")
            if 3 <= len(s.split()) <= MAX_EVIDENCE_WORDS and not s.endswith("..."):
                return s + "."
            return None
    return None


def grounded_reply(passage: str, answer: str) -> str:
    """The evidence sentence when there is a clean one, otherwise the short answer."""
    return evidence_sentence(passage, answer) or f"{_clean(answer)}."


def chat(system: str, question: str, reply: str) -> Chat:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]


def squad_chats(n: int, seed: int = 0, split: str = "train") -> Iterator[Chat]:
    """SQuAD 2.0 with the paragraph as context: evidence answers, ~15% 'not sure'."""
    from datasets import load_dataset

    rng = random.Random(seed)
    made = 0
    ds = load_dataset("rajpurkar/squad_v2", split=split, streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=20_000):
        if made >= n:
            return
        passage = f"{row['title'].replace('_', ' ')}: {row['context']}"
        answers = row["answers"]["text"]
        if answers:
            if _clean(answers[0]).lower() not in trim(passage).lower():
                continue  # the answer falls outside the part of the passage the model sees
            reply = grounded_reply(passage, answers[0])
        else:
            if rng.random() > 0.35:
                continue
            reply = rng.choice(NOT_SURE)
        made += 1
        yield chat(with_passage(SYSTEM_PROMPT, passage), row["question"].strip(), reply)


def article_pool(n: int) -> list[tuple[str, str, str]]:
    """(title, question-ready lead answer, full text) for the first ``n`` usable articles."""
    from babygpt.data.simple_qa import lead_answer, usable_title
    from babygpt.rag.index import wikipedia_articles

    pool = []
    for title, text in wikipedia_articles("simple-wikipedia"):
        if len(pool) >= n:
            break
        answer = lead_answer(text)
        if answer and usable_title(title):
            pool.append((title, answer, text))
    return pool


def simple_chats(pool: list[tuple[str, str, str]], seed: int = 0) -> Iterator[Chat]:
    """Simple questions: 45% with the right passage, 25% a distractor, 30% no passage."""
    from babygpt.data.simple_qa import WHAT_Q, WHO_Q, is_person

    rng = random.Random(seed)
    for title, answer, text in pool:
        question = rng.choice(WHO_Q if is_person(text) else WHAT_Q).format(t=title)
        r = rng.random()
        if r < 0.45:
            passage = f"{title}: {answer}"
        elif r < 0.70:
            other = rng.choice(pool)
            passage = None if other[0] == title else f"{other[0]}: {other[1]}"
        else:
            passage = None
        yield chat(with_passage(SYSTEM_PROMPT, passage), question, answer)


def trivia_chats(known_path, searcher, seed: int = 0) -> Iterator[Chat]:
    """Trivia with a retrieved passage: evidence answer if the passage has it, a direct
    answer if the base model knows it, otherwise (sometimes) 'not sure'."""
    import json
    from pathlib import Path

    rng = random.Random(seed)
    rows = [json.loads(line) for line in Path(known_path).read_text().splitlines() if line]
    passages = searcher.search_many([r["question"] for r in rows], k=1)
    for r, hits in zip(rows, passages, strict=True):
        passage = hits[0] if hits else None
        q, a = r["question"], r["answer"]
        if passage and _clean(a).lower() in trim(passage).lower():
            yield chat(with_passage(SYSTEM_PROMPT, passage), q, grounded_reply(passage, a))
        elif r["known"]:
            yield chat(with_passage(SYSTEM_PROMPT, passage), q, f"{_clean(a)}.")
        elif rng.random() < 0.15:
            yield chat(with_passage(SYSTEM_PROMPT, passage), q, rng.choice(NOT_SURE))


def everyday_chats(epochs: int = 3) -> Iterator[Chat]:
    """~2.2K simple multi-turn everyday conversations made for small models (SmolLM)."""
    from datasets import load_dataset

    ds = list(load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft"))
    for _ in range(epochs):
        for row in ds:
            msgs = [m for m in row["messages"] if m["role"] in ("user", "assistant")]
            if len(msgs) >= 2:
                yield [{"role": "system", "content": SYSTEM_PROMPT}, *msgs]


def with_distractor(c: Chat, pool, rng: random.Random, rate: float = 0.1) -> Chat:
    """Give some ordinary chats an unrelated passage, so a passage never derails a chat."""
    if not pool or rng.random() >= rate:
        return c
    title, answer, _ = rng.choice(pool)
    if c and c[0]["role"] == "system":
        return [
            {"role": "system", "content": with_passage(c[0]["content"], f"{title}: {answer}")},
            *c[1:],
        ]
    return [{"role": "system", "content": with_passage(SYSTEM_PROMPT, f"{title}: {answer}")}, *c]


def multi_turn_chats(n: int, singles: list[Chat], seed: int = 0) -> Iterator[Chat]:
    """Chats of 2-4 exchanges that change topic every turn, built from single exchanges
    (simple questions, identity, maths, short chats, 'I don't know', refusals)."""
    rng = random.Random(seed)
    usable = [c for c in singles if len(c) == 3 and c[0]["role"] == "system"]
    for _ in range(n):
        picks = rng.sample(usable, rng.randint(2, 4))
        messages: Chat = [{"role": "system", "content": SYSTEM_PROMPT}]
        for c in picks:
            messages += c[1:]
        yield messages
