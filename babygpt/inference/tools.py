"""Tools BabyGPT can call while it writes a reply: a calculator and a Wikipedia search.

The model writes an expression between calculator tags and stops there:
    <calc>4821 * 37</calc>
The engine runs the calculator and writes the result back into the reply:
    <calc>4821 * 37</calc><result>178377</result>
and the model carries on from there. A small model can't multiply big numbers in its
head, but it can learn when to ask, and copying an answer is easy.

Search works the same way: the model writes ``<search>capital of Japan</search>`` and the
engine inserts the best Wikipedia passage as ``<context>...</context>``, which the model
then answers from. A 42M model can't memorise the world, but it can read.
"""

from __future__ import annotations

import ast
import operator
import os
from collections.abc import Callable

CALC_OPEN, CALC_CLOSE = "<calc>", "</calc>"
RESULT_OPEN, RESULT_CLOSE = "<result>", "</result>"
SEARCH_OPEN, SEARCH_CLOSE = "<search>", "</search>"
CONTEXT_OPEN, CONTEXT_CLOSE = "<context>", "</context>"
# Words of a search result inserted into the chat. v1 sees only 512 tokens, so 110; v2 sees
# 2048 and its scripts set BABYGPT_CONTEXT_WORDS=250 (more of the article, more answers).
CONTEXT_WORDS = int(os.environ.get("BABYGPT_CONTEXT_WORDS", "110"))
NOT_FOUND = "nothing found"

_OPS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> str:
    """Evaluate +, -, *, / on numbers (also × and ÷). Never runs other code.

    Returns the result as text, or "error" for anything else (names, huge numbers, ...).
    """
    text = expression.replace("×", "*").replace("÷", "/").replace(",", "").strip()
    if not text or len(text) > 64:
        return "error"
    try:
        value = _eval(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError, OverflowError):
        return "error"
    if isinstance(value, float):
        value = int(value) if value.is_integer() else round(value, 6)
    return str(value)


def _eval(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Mult) and abs(left) * abs(right) > 1e15:
            raise ValueError("too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator_call(text: str) -> str | None:
    """If ``text`` has just closed a calculator call, return the result to insert."""
    if not text.endswith(CALC_CLOSE):
        return None
    start = text.rfind(CALC_OPEN)
    if start == -1:
        return None
    expression = text[start + len(CALC_OPEN) : -len(CALC_CLOSE)]
    return f"{RESULT_OPEN}{calculate(expression)}{RESULT_CLOSE}"


def context_block(passage: str | None) -> str:
    """The text inserted after a search: the passage, trimmed, or 'nothing found'."""
    if not passage:
        return f"{CONTEXT_OPEN}{NOT_FOUND}{CONTEXT_CLOSE}"
    words = passage.split()
    text = " ".join(words[:CONTEXT_WORDS]) + (" ..." if len(words) > CONTEXT_WORDS else "")
    return f"{CONTEXT_OPEN}{text}{CONTEXT_CLOSE}"


def search_call(text: str, searcher) -> str | None:
    """If ``text`` has just closed a search call, return the context block to insert."""
    if searcher is None or not text.endswith(SEARCH_CLOSE):
        return None
    start = text.rfind(SEARCH_OPEN)
    if start == -1:
        return None
    query = text[start + len(SEARCH_OPEN) : -len(SEARCH_CLOSE)].strip()[:200]
    hits = searcher.search(query, k=1) if query else []
    return context_block(hits[0] if hits else None)


def tool_hook(tok, searcher=None) -> Callable[[list[int]], list[int]]:
    """For Engine.stream: given the reply's ids so far, return ids to insert (or none).

    Handles the calculator always, and search when a ``searcher`` (WikiSearch) is given.
    """

    def hook(ids: list[int]) -> list[int]:
        tail = tok.decode(ids[-80:])
        result = calculator_call(tail) or search_call(tail, searcher)
        if result:
            return tok.encode_ordinary(result)
        # The v2 tokenizer has a "><" token, so the model may write "</calc><" in one go,
        # starting the result tag itself. Answer that too, minus the "<" it already wrote.
        if tail.endswith(f"{CALC_CLOSE}<") or tail.endswith(f"{SEARCH_CLOSE}<"):
            head = tail[:-1]
            result = calculator_call(head) or search_call(head, searcher)
            if result:
                return tok.encode_ordinary(result[1:])
        return []

    return hook


def inside_tool_call(tok) -> Callable[[list[int]], bool]:
    """For Engine.stream(greedy_when=...): True while the model is writing a tool call.

    A search query or calculation should be copied exactly, not sampled at random.
    """

    def check(ids: list[int]) -> bool:
        tail = tok.decode(ids[-60:])
        return any(
            tail.rfind(open_) > tail.rfind(close)
            for open_, close in ((SEARCH_OPEN, SEARCH_CLOSE), (CALC_OPEN, CALC_CLOSE))
        )

    return check


def calculator_hook(tok) -> Callable[[list[int]], list[int]]:
    """Calculator only (kept for callers that don't use search)."""
    return tool_hook(tok, None)
