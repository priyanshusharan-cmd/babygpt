"""Turn conversations into token ids for chat fine-tuning.

A conversation becomes:
    <|bos|><|user|>question<|end|><|assistant|>answer<|end|><|user|>...

The mask marks which tokens the model is trained to *produce*: the assistant's words and
the <|end|> that closes each assistant turn (so it learns when to stop). User text is
never a training target, so the model learns to answer, not to imitate users.
"""

from __future__ import annotations

from typing import Any

from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.tokenizer.special import ASSISTANT, BOS, END, USER

ROLES = {"user": USER, "assistant": ASSISTANT}


def _turns(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Keep user/assistant turns; fold a leading system message into the first user turn."""
    turns: list[tuple[str, str]] = []
    system = ""
    for m in messages:
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role == "system":
            system = content
        elif role in ROLES and content:
            if system and role == "user" and not turns:
                content = f"{system}\n\n{content}"
            turns.append((role, content))
    return turns


def render_conversation(
    messages: list[dict[str, Any]], tok: BPETokenizer, max_len: int, whole_turns: bool = False
) -> tuple[list[int], list[int]] | None:
    """Return (ids, mask) with mask=1 on tokens to train on, or None if nothing to learn.

    By default a long conversation is cut at ``max_len``, which can cut a reply in half. With
    ``whole_turns`` it ends after the last assistant reply that fits completely instead, so
    every training reply still ends with its <|end|>.

    User text goes through encode_ordinary, so a user typing "<|assistant|>" can't fake a turn.
    """
    sp = tok.special_tokens
    ids, mask = [sp[BOS]], [0]
    last_fit = 0  # length after the last complete assistant turn that fits in max_len
    for role, content in _turns(messages):
        body = tok.encode_ordinary(content)
        ids += [sp[ROLES[role]], *body, sp[END]]
        learn = 1 if role == "assistant" else 0
        mask += [0] + [learn] * (len(body) + 1)
        if role == "assistant" and len(ids) <= max_len:
            last_fit = len(ids)
        if len(ids) > max_len:
            break
    cut = last_fit if whole_turns else max_len
    ids, mask = ids[:cut], mask[:cut]
    if sum(mask[1:]) == 0:
        return None  # e.g. truncated before any assistant token: would give a NaN loss
    return ids, mask


def render_prompt(messages: list[dict[str, Any]], tok: BPETokenizer) -> list[int]:
    """Ids for a conversation so far, ending with <|assistant|> so the model answers next."""
    sp = tok.special_tokens
    ids = [sp[BOS]]
    for role, content in _turns(messages):
        ids += [sp[ROLES[role]], *tok.encode_ordinary(content), sp[END]]
    return ids + [sp[ASSISTANT]]
