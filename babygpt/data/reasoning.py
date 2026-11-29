"""Step-by-step maths problems for teaching BabyGPT to reason before answering.

Every problem comes with a worked solution written the way a person does it on paper
(column addition with carries, subtraction with borrows, multiplication by place value),
so the answers are always correct and the supply is unlimited.

Two reply styles share the same problems:
- think:  "<think> ...worked steps... </think> The answer is 85."
- direct: "The answer is 85."
A system message picks the style, so one model can do both and we can measure the gap.

Usage (tokenize a training mix of maths and general chat):
    python -m babygpt.data.reasoning --tokenizer tokenizers/bpe32k.json --out data/sft_reason
"""

from __future__ import annotations

import argparse
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from babygpt.inference.tools import CALC_CLOSE, CALC_OPEN, RESULT_CLOSE, RESULT_OPEN

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
SYSTEM_THINK = "Think step by step inside <think> tags, then give the final answer."
SYSTEM_DIRECT = "Give only the final answer."
PLACES = ["ones", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands"]
TASKS = ["add", "sub", "mul", "word", "calc"]

NAMES = ["Riya", "Aman", "Sara", "Kabir", "Meera", "Leo", "Zoya", "Arjun", "Nina", "Omar"]
ITEMS = ["apples", "pencils", "marbles", "stickers", "books", "coins", "cookies", "stamps"]


@dataclass
class Problem:
    task: str
    prompt: str
    thinking: str
    answer: int


def add_steps(a: int, b: int) -> list[str]:
    """Column addition from the right, one line per column."""
    da, db = str(a)[::-1], str(b)[::-1]
    steps, carry = [], 0
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        total = x + y + carry
        expr = f"{x} + {y}" + (f" + {carry}" if carry else "")
        carry, digit = divmod(total, 10)
        note = f", write {digit}, carry 1" if carry else f", write {digit}"
        steps.append(f"{PLACES[i]}: {expr} = {total}{note}")
    if carry:
        steps.append(f"{PLACES[max(len(da), len(db))]}: write the carried 1")
    return steps


def sub_steps(a: int, b: int) -> list[str]:
    """Column subtraction with borrowing (a >= b)."""
    da, db = str(a)[::-1], str(b)[::-1]
    steps, borrow = [], 0
    for i in range(len(da)):
        x = int(da[i]) - borrow
        y = int(db[i]) if i < len(db) else 0
        if x < y:
            steps.append(
                f"{PLACES[i]}: {x} is less than {y}, borrow 1, {x + 10} - {y} = {x + 10 - y}"
            )
            borrow = 1
        else:
            steps.append(f"{PLACES[i]}: {x} - {y} = {x - y}")
            borrow = 0
    return steps


def mul_steps(a: int, b: int) -> list[str]:
    """Multiply a multi-digit number by a single digit using place values."""
    parts = [int(d) * 10**i for i, d in enumerate(str(a)[::-1]) if d != "0"][::-1]
    products = [p * b for p in parts]
    split = " + ".join(f"{p} × {b}" for p in parts)
    steps = [f"split {a} by place value: {a} × {b} = {split}"]
    steps += [f"{p} × {b} = {q}" for p, q in zip(parts, products, strict=True)]
    if len(products) > 1:
        steps.append(f"add them: {' + '.join(map(str, products))} = {a * b}")
    return steps


def _number(rng: random.Random, digits: int) -> int:
    return rng.randint(10 ** (digits - 1) if digits > 1 else 0, 10**digits - 1)


def _arith(rng: random.Random, op: str) -> tuple[int, int, list[str], int, str]:
    if op == "add":
        a, b = _number(rng, rng.randint(1, 4)), _number(rng, rng.randint(1, 4))
        return a, b, add_steps(a, b), a + b, "+"
    if op == "sub":
        a, b = sorted(
            (_number(rng, rng.randint(1, 4)), _number(rng, rng.randint(1, 4))), reverse=True
        )
        return a, b, sub_steps(a, b), a - b, "-"
    a, b = _number(rng, rng.randint(2, 3)), rng.randint(2, 9)
    return a, b, mul_steps(a, b), a * b, "×"


def calc_problem(rng: random.Random) -> Problem:
    """Numbers too big to work out by hand: ask the calculator, then use its result."""
    if rng.random() < 0.6:
        a, b = _number(rng, rng.randint(3, 4)), _number(rng, rng.randint(2, 3))
        expr, sym, ans = f"{a} * {b}", "×", a * b
    else:
        b, ans = _number(rng, rng.randint(2, 3)), _number(rng, rng.randint(2, 3))
        a = b * ans  # always divides exactly
        expr, sym = f"{a} / {b}", "÷"
    word = {"×": "times", "÷": "divided by"}[sym]
    prompt = rng.choice(
        [f"What is {a} {sym} {b}?", f"Calculate {a} {sym} {b}.", f"What is {a} {word} {b}?"]
    )
    thinking = "\n".join(
        [
            "These numbers are big, so I'll use the calculator.",
            f"{CALC_OPEN}{expr}{CALC_CLOSE}{RESULT_OPEN}{ans}{RESULT_CLOSE}",
            f"So {a} {sym} {b} = {ans}.",
        ]
    )
    return Problem("calc", prompt, thinking, ans)


def make_problem(rng: random.Random, task: str | None = None) -> Problem:
    task = task or rng.choice(TASKS)
    if task == "calc":
        return calc_problem(rng)
    if task in ("add", "sub", "mul"):
        a, b, steps, ans, sym = _arith(rng, task)
        word = {"add": "plus", "sub": "minus", "mul": "times"}[task]
        prompt = rng.choice(
            [f"What is {a} {sym} {b}?", f"Calculate {a} {sym} {b}.", f"What is {a} {word} {b}?"]
        )
        intro = f"Work out {a} {sym} {b} column by column from the right." if task != "mul" else ""
        lines = ([intro] if intro else []) + steps + [f"So {a} {sym} {b} = {ans}."]
        return Problem(task, prompt, "\n".join(lines), ans)

    # word problem: pick an operation and wrap it in a short story
    op = rng.choice(["add", "sub", "mul"])
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    if op == "add":
        a, b = rng.randint(5, 500), rng.randint(5, 500)
        prompt = f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?"
        setup, steps, ans, sym = (
            f"Getting more means adding: {a} + {b}.",
            add_steps(a, b),
            a + b,
            "+",
        )
    elif op == "sub":
        a = rng.randint(20, 900)
        b = rng.randint(1, a)
        prompt = f"{name} had {a} {item} and gave away {b}. How many {item} are left?"
        setup, steps, ans, sym = (
            f"Giving away means subtracting: {a} - {b}.",
            sub_steps(a, b),
            a - b,
            "-",
        )
    else:
        a, b = rng.randint(2, 9), rng.randint(11, 99)
        prompt = (
            f"{name} has {a} bags with {b} {item} in each bag. How many {item} are there in total?"
        )
        setup, steps, ans, sym = (
            f"Equal groups means multiplying: {b} × {a}.",
            mul_steps(b, a),
            a * b,
            "×",
        )
        a, b = b, a
    lines = [setup, *steps, f"So {a} {sym} {b} = {ans}."]
    return Problem("word", prompt, "\n".join(lines), ans)


def reply_text(problem: Problem, think: bool) -> str:
    final = f"The answer is {problem.answer}."
    return f"{THINK_OPEN}\n{problem.thinking}\n{THINK_CLOSE}\n{final}" if think else final


def conversation(problem: Problem, think: bool) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_THINK if think else SYSTEM_DIRECT},
        {"role": "user", "content": problem.prompt},
        {"role": "assistant", "content": reply_text(problem, think)},
    ]


def iter_conversations(n: int, seed: int, think_ratio: float = 0.75) -> Iterator[list[dict]]:
    rng = random.Random(seed)
    for _ in range(n):
        yield conversation(make_problem(rng), think=rng.random() < think_ratio)


def extract_answer(text: str) -> int | None:
    """The number after 'The answer is', or the last number in the text."""
    after = text.split(THINK_CLOSE)[-1]
    m = re.search(r"answer is\s*(-?\d+)", after) or re.search(r"answer is\s*(-?\d+)", text)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", after)
    return int(nums[-1]) if nums else None


def split_thinking(text: str) -> tuple[str, str]:
    """Split a reply into (thinking, final answer). Thinking is '' if there is none."""
    if THINK_OPEN in text:
        body = text.split(THINK_OPEN, 1)[1]
        if THINK_CLOSE in body:
            thinking, final = body.split(THINK_CLOSE, 1)
            return thinking.strip(), final.strip()
        return body.strip(), ""
    return "", text.strip()


def interleave(sources: list[tuple[Iterator, int]], seed: int) -> Iterator:
    """Shuffle several sources together, picking each in proportion to its size."""
    rng = random.Random(seed)
    live = [(it, n) for it, n in sources if n > 0]
    while live:
        it, _ = rng.choices(live, weights=[n for _, n in live])[0]
        try:
            yield next(it)
        except StopIteration:
            live = [s for s in live if s[0] is not it]


def main(argv: list[str] | None = None) -> None:
    from babygpt.data.prepare_sft import prepare, stream_conversations
    from babygpt.tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Tokenize a maths-reasoning + chat training mix.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--maths", type=int, default=80_000, help="synthetic maths conversations")
    parser.add_argument(
        "--chat", type=int, default=30_000, help="general chat conversations to keep"
    )
    parser.add_argument(
        "--identity", type=int, default=0, help="identity, facts and refusal conversations"
    )
    parser.add_argument("--qa", type=int, default=0, help="short-answer factual questions")
    parser.add_argument("--max-len", type=int, default=513)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)

    from babygpt.data import factual_qa, identity

    def mix() -> Iterator[list[dict]]:
        rng = random.Random(args.seed)
        # Half of the real chats and factual questions get BabyGPT's system prompt, so the
        # model learns to use it (identity) without it changing how it answers anything else.
        chat = islice(stream_conversations(), args.chat) if args.chat else iter(())
        chat = (identity.with_system_prompt(c, rng) for c in chat)
        qa = factual_qa.iter_conversations(args.qa, args.seed)
        qa = (identity.with_system_prompt(c, rng) for c in qa)
        yield from interleave(
            [
                (iter_conversations(args.maths, args.seed), args.maths),
                (chat, args.chat),
                (identity.iter_conversations(args.identity, args.seed), args.identity),
                (qa, args.qa),
            ],
            args.seed,
        )

    tok = BPETokenizer.load(args.tokenizer)
    meta = prepare(mix(), tok, Path(args.out), args.max_len, val_percent=2.0)
    print(
        f"conversations {meta['conversations']} | tokens {meta['tokens']} -> {args.out}", flush=True
    )


if __name__ == "__main__":
    main()
    import os

    os._exit(0)
