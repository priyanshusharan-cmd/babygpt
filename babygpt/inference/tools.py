"""Tools BabyGPT can call while it writes a reply. For now: a calculator.

The model writes an expression between calculator tags and stops there:
    <calc>4821 * 37</calc>
The engine runs the calculator and writes the result back into the reply:
    <calc>4821 * 37</calc><result>178377</result>
and the model carries on from there. A small model can't multiply big numbers in its
head, but it can learn when to ask, and copying an answer is easy.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

CALC_OPEN, CALC_CLOSE = "<calc>", "</calc>"
RESULT_OPEN, RESULT_CLOSE = "<result>", "</result>"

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


def calculator_hook(tok) -> Callable[[list[int]], list[int]]:
    """For Engine.stream: given the reply's ids so far, return ids to insert (or none)."""

    def hook(ids: list[int]) -> list[int]:
        result = calculator_call(tok.decode(ids[-48:]))
        return tok.encode_ordinary(result) if result else []

    return hook
