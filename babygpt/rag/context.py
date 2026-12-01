"""Context-first retrieval (v1.5): look up first, then let the model answer.

Instead of the model writing <search> mid-reply (a 42M model garbles queries and loops),
the app searches Wikipedia for the user's question *before* the model starts, and puts the
best passage into the system prompt:

    You are BabyGPT, ... say when you don't know.

    Wikipedia passage (may or may not help):
    Mona Lisa: The Mona Lisa is a portrait painted by Leonardo da Vinci ...

The model is trained the same way (RAFT-style): sometimes the passage holds the answer and
it answers from it, sometimes the passage is unrelated (a distractor) and it must ignore it,
sometimes there is no passage. That teaches it to use a passage only when it helps.
"""

from __future__ import annotations

import re

from babygpt.inference.tools import CONTEXT_WORDS

PASSAGE_HEADER = "Wikipedia passage (may or may not help):"
QUESTION_WORDS = (
    "what", "who", "whom", "whose", "where", "when", "which", "why", "how", "is", "are",
    "was", "were", "do", "does", "did", "can", "tell me", "explain", "define", "describe",
    "name", "list", "give me",
)  # fmt: skip
PERSONAL = re.compile(r"\b(you|your|yours|yourself|i|me|my|mine|myself|we|our)\b", re.I)


def trim(passage: str, words: int = CONTEXT_WORDS) -> str:
    w = passage.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def with_passage(system: str, passage: str | None) -> str:
    """The system prompt with a Wikipedia passage appended (or unchanged without one)."""
    if not passage:
        return system
    return f"{system}\n\n{PASSAGE_HEADER}\n{trim(passage)}"


def wants_lookup(message: str) -> bool:
    """Is this a question about the world (worth a Wikipedia lookup)?

    Skips chit-chat, requests to write things, maths, and questions about the user or the
    assistant ("who are you", "what's my name"), which a passage would only confuse.
    """
    text = message.strip().lower()
    # "tell me about X" / "can you explain X" ask about X, not about the user or assistant.
    about = re.sub(r"\b(tell me|give me|show me|can you|could you|do you know)\b", "", text)
    if len(text.split()) < 2 or PERSONAL.search(about):
        return False
    if re.search(r"\d\s*[-+*/x×÷]\s*\d", text):
        return False  # arithmetic: the calculator handles it
    if text.startswith(("write", "compose", "draft", "translate", "summarize", "summarise")):
        return False
    return text.endswith("?") or text.startswith(QUESTION_WORDS) or "capital of" in text


def retrieve(message: str, searcher) -> str | None:
    """The best passage for a world question, or None."""
    if searcher is None or not wants_lookup(message):
        return None
    hits = searcher.search(message, k=1)
    return hits[0] if hits else None
