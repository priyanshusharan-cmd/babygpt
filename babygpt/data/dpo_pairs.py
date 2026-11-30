"""Preference pairs for DPO: the same prompt with a better and a worse reply.

    python -m babygpt.data.dpo_pairs --tokenizer tokenizers/bpe32k.json --out data/dpo_v1_4 \\
        --n 40000

Fine-tuning shows the model good replies; DPO also shows it what *not* to do, by contrast.
Each pair teaches one behaviour:
- facts:     the right answer  vs  a confident answer to a different question
- honesty:   "I couldn't find it" when the passage lacks the answer  vs  a confident guess
- loops:     a normal reply  vs  the same reply stuck repeating a sentence
- stopping:  a reply that ends  vs  one that rambles on into unrelated text
- identity:  the name and maker from the system prompt  vs  another persona's
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import torch

Pair = tuple[list[dict[str, Any]], str, str]  # (prompt messages, chosen reply, rejected reply)


def loop(reply: str, rng: random.Random) -> str:
    """The reply with one of its sentences repeated over and over."""
    sentences = [s for s in reply.split(". ") if s.strip()]
    s = rng.choice(sentences).rstrip(".")
    return f"{reply} {(s + '. ') * rng.randint(3, 5)}".strip()


def ramble(reply: str, other: str) -> str:
    return f"{reply} {other} {other.split('. ')[0]}"


def qa_pairs(chats: list[list[dict]], rng: random.Random) -> Iterator[Pair]:
    """Facts pairs from single-turn Q&A chats: the right answer vs another chat's answer."""
    for chat in chats:
        other = rng.choice(chats)
        if other is chat:
            continue
        answer, wrong = chat[-1]["content"], other[-1]["content"]
        if "<search>" in answer:  # keep the search part, swap only the final answer
            head, sep, _ = answer.rpartition("</context>")
            wrong = head + sep + wrong.rpartition("</context>")[2]
        yield chat[:-1], answer, wrong


def honesty_pairs(chats: list[list[dict]], rng: random.Random) -> Iterator[Pair]:
    """Not-found search chats: 'couldn't find it' vs a confident answer from elsewhere."""
    answers = [c[-1]["content"].rpartition("</context>")[2] for c in chats]
    for chat in chats:
        reply = chat[-1]["content"]
        head, sep, final = reply.rpartition("</context>")
        if "not sure" not in final and "rather not guess" not in final:
            continue
        guess = rng.choice([a for a in answers[:200] if "not sure" not in a] or ["Paris."])
        yield chat[:-1], reply, head + sep + guess


def style_pairs(chats: list[list[dict]], rng: random.Random) -> Iterator[Pair]:
    """Loops and rambling, from ordinary chat replies."""
    replies = [c[-1]["content"] for c in chats]
    for chat in chats:
        reply = chat[-1]["content"]
        if "<search>" in reply or len(reply.split()) > 120:
            continue
        bad = loop(reply, rng) if rng.random() < 0.5 else ramble(reply, rng.choice(replies))
        yield chat[:-1], reply, bad


def identity_pairs(n: int, rng: random.Random) -> Iterator[Pair]:
    from babygpt.data import identity

    for _ in range(n):
        p = identity.BABYGPT if rng.random() < 0.3 else identity.random_persona(rng)
        other = identity.random_persona(rng)
        if other.name == p.name:
            continue
        qs, answers = identity.IDENTITY["name"]
        template = rng.choice(answers)
        prompt = [
            {"role": "system", "content": identity.system_prompt(p)},
            {"role": "user", "content": rng.choice(qs)},
        ]
        yield prompt, identity._fill(template, p), identity._fill(template, other)


def tokenize_pair(pair: Pair, tok, max_len: int) -> tuple | None:
    from babygpt.data.chat_format import render_conversation

    prompt, chosen, rejected = pair
    out = []
    for reply in (chosen, rejected):
        r = render_conversation(
            [*prompt, {"role": "assistant", "content": reply}], tok, max_len, whole_turns=True
        )
        if r is None or r[0][-1] != tok.special_tokens["<|end|>"]:
            return None  # too long to fit with its <|end|>
        out.append(r)
    (c_ids, c_mask), (r_ids, r_mask) = out
    return c_ids, c_mask, r_ids, r_mask


def build(n: int, seed: int, include_chat: bool = True) -> list[Pair]:
    from babygpt.data import search_qa, simple_qa
    from babygpt.data.prepare_sft import stream_conversations

    rng = random.Random(seed)
    simple = list(simple_qa.iter_conversations(n // 3, seed))
    squad = list(search_qa.squad_conversations(n // 3, seed))
    chats = []
    if include_chat:
        for c in islice(stream_conversations(), n):
            if len(c) >= 2 and c[-1]["role"] == "assistant" and len(chats) < n // 4:
                first = [m for m in c if m["role"] in ("user", "assistant")][:2]
                if len(first) == 2 and first[0]["role"] == "user":
                    chats.append(first)
    pairs: list[Pair] = []
    pairs += list(qa_pairs(simple + [c for c in squad if "not sure" not in c[-1]["content"]], rng))
    pairs += list(honesty_pairs(squad, rng))
    pairs += list(style_pairs(chats + simple, rng))
    pairs += list(identity_pairs(n // 10, rng))
    rng.shuffle(pairs)
    return pairs[:n]


def main(argv: list[str] | None = None) -> None:
    from babygpt.tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Build DPO preference pairs.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=40_000)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args(argv)
    tok = BPETokenizer.load(args.tokenizer)
    rows = [t for p in build(args.n, args.seed) if (t := tokenize_pair(p, tok, args.max_len))]
    n_val = max(1, len(rows) // 50)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"train": rows[n_val:], "val": rows[:n_val], "fingerprint": tok.fingerprint()},
               out / "pairs.pt")  # fmt: skip
    print(f"{len(rows) - n_val:,} train / {n_val:,} val preference pairs -> {out}", flush=True)


if __name__ == "__main__":
    main()
    import os

    os._exit(0)  # the streaming client can leave threads that keep the process alive
