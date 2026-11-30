import torch

from babygpt.data.reasoning import extract_answer, make_problem, reply_text
from babygpt.inference.engine import Engine
from babygpt.inference.tools import calculate, calculator_call


def test_calculate_basic_and_safe():
    assert calculate("4821 * 37") == "178377"
    assert calculate("478 × 740") == "353720"
    assert calculate("353720 / 740") == "478"
    assert calculate("7 / 2") == "3.5"
    assert calculate("2 + 3 * 4") == "14"
    assert calculate("-5 + 2") == "-3"
    for bad in ["__import__('os')", "abs(-1)", "1/0", "9" * 70, "2 ** 9999", "x + 1", ""]:
        assert calculate(bad) == "error"


def test_calculator_call_only_after_closing_tag():
    assert calculator_call("Let me check. <calc>12 * 12</calc>") == "<result>144</result>"
    assert calculator_call("<calc>12 * 12") is None
    assert calculator_call("no tool here") is None


def test_engine_inserts_tool_tokens(tiny_model):
    trigger = Engine(tiny_model).generate([1, 2, 3], max_new_tokens=1, temperature=0)[0]
    inserted = [7, 8, 9]

    def tool(reply):  # fire once, right after the first generated token
        return inserted if reply == [trigger] else []

    events = list(Engine(tiny_model).stream([1, 2, 3], max_new_tokens=6, temperature=0, tool=tool))
    assert [e.id for e in events[:4]] == [trigger, *inserted]
    assert [e.tool for e in events[:4]] == [False, True, True, True]
    assert len(events) == 6  # inserted tokens count toward the budget

    # The model continues as if it had written the inserted tokens itself.
    prefix = [1, 2, 3, trigger, *inserted]
    expected = Engine(tiny_model).generate(prefix, max_new_tokens=2, temperature=0)
    assert [e.id for e in events[4:]] == expected
    assert torch.is_grad_enabled()


def test_calc_problems_answer_with_the_calculator():
    import random

    rng = random.Random(0)
    for _ in range(50):
        p = make_problem(rng, "calc")
        text = reply_text(p, think=True)
        assert "<calc>" in text and extract_answer(text) == p.answer
        expr = text.split("<calc>")[1].split("</calc>")[0]
        assert calculate(expr) == str(p.answer)


def test_inside_tool_call_detects_open_calls():
    from babygpt.inference.tools import inside_tool_call
    from babygpt.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.train("search calc Hamlet " * 30, vocab_size=256 + 10 + 4)
    check = inside_tool_call(tok)
    assert check(tok.encode_ordinary("ok <search>Who wrote Ham"))
    assert not check(tok.encode_ordinary("<search>Hamlet</search><context>x</context>It"))
    assert check(tok.encode_ordinary("<calc>12 *"))
    assert not check(tok.encode_ordinary("plain text"))
