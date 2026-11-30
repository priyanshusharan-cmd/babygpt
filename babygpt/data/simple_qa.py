"""Simple questions answered from the opening of Simple English Wikipedia articles.

"What is photosynthesis?", "Who was Mahatma Gandhi?", "Tell me about Mount Everest." are
the questions people actually ask a small assistant. Each article's first sentences are a
good short answer, and the v1.2.0 base model read all of Simple Wikipedia twice during
pretraining, so these chats teach it to recall what it read. Some answer directly, some
through the search tool, so it learns both.

Articles about the facts test's subjects are skipped, so that test stays fair.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from typing import Any

from babygpt.data.search_qa import search_reply
from babygpt.eval.facts import FACTS

MAX_ANSWER_WORDS = 60
_HELD_OUT = [s.lower() for s, *_ in FACTS] + [q.lower() for _, q, _, _ in FACTS]

WHAT_Q = ["What is {t}?", "What is {t}", "Tell me about {t}.", "Explain what {t} is.",
          "What do you know about {t}?", "Can you tell me what {t} is?"]  # fmt: skip
WHO_Q = ["Who is {t}?", "Who was {t}?", "Tell me about {t}.", "Who is {t}", "Do you know {t}?"]


def lead_answer(text: str) -> str | None:
    """The article's first one or two sentences, cleaned, or None if unusable."""
    first = next((p.strip() for p in text.split("\n") if len(p.split()) >= 6), "")
    first = re.sub(r"\s*\([^()]*\)", "", first)  # drop (pronunciations, dates, ...)
    first = re.sub(r"\s+", " ", first).strip()
    sentences = re.split(r"(?<=[.!?])\s+", first)
    answer = sentences[0]
    if len(sentences) > 1 and len((answer + " " + sentences[1]).split()) <= MAX_ANSWER_WORDS:
        answer += " " + sentences[1]
    words = answer.split()
    if len(words) < 6 or len(words) > MAX_ANSWER_WORDS or not answer.endswith("."):
        return None
    vague = ("may refer to", "can refer to", "can mean", "may mean", "used in many ways")
    if any(v in answer.lower() for v in vague):
        return None  # disambiguation pages, not answers
    return answer


def is_person(text: str) -> bool:
    return bool(re.search(r"\((born|\d{3,4}\s*[–-])", text[:300]))


def usable_title(title: str) -> bool:
    t = title.lower()
    if re.fullmatch(r"[\d\s,.–-]+", title) or len(title) > 60 or "(" in title:
        return False  # years, dates, disambiguation-style titles
    if t.startswith(("list of", "lists of")):
        return False
    return not any(t in h or h in t for h in _HELD_OUT)


def conversation(rng: random.Random, title: str, text: str) -> list[dict[str, Any]] | None:
    answer = lead_answer(text)
    if answer is None or not usable_title(title):
        return None
    templates = WHO_Q if is_person(text) else WHAT_Q
    question = rng.choice(templates).format(t=title)
    if rng.random() < 0.4:  # answer through the search tool, as at chat time
        reply = search_reply(question, f"{title}: {answer}", answer)
    else:
        reply = answer
    return [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]


def iter_conversations(n: int, seed: int = 0) -> Iterator[list[dict[str, Any]]]:
    from babygpt.rag.index import wikipedia_articles

    rng = random.Random(seed)
    made = 0
    for title, text in wikipedia_articles("simple-wikipedia"):
        if made >= n:
            return
        chat = conversation(rng, title, text)
        if chat is not None:
            made += 1
            yield chat
