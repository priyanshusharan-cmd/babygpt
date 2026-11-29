import random
import re

import pytest

from babygpt.data.reasoning import (
    SYSTEM_DIRECT,
    SYSTEM_THINK,
    add_steps,
    conversation,
    extract_answer,
    iter_conversations,
    make_problem,
    mul_steps,
    split_thinking,
    sub_steps,
)


@pytest.mark.parametrize("task", ["add", "sub", "mul", "word"])
def test_answers_are_correct(task):
    rng = random.Random(0)
    for _ in range(300):
        p = make_problem(rng, task)
        a, sym, b = re.search(r"(\d+) ([+\-×]) (\d+) = ", p.thinking.splitlines()[-1]).groups()
        expected = {"+": int(a) + int(b), "-": int(a) - int(b), "×": int(a) * int(b)}[sym]
        assert p.answer == expected
        assert p.thinking.splitlines()[-1] == f"So {a} {sym} {b} = {expected}."


def test_every_arithmetic_step_is_true():
    """Each 'x + y = z' line in the worked steps must be correct arithmetic."""
    rng = random.Random(1)
    checked = 0
    for _ in range(500):
        p = make_problem(rng)
        for line in p.thinking.splitlines():
            line = line.split(":")[-1].split(",")[0].rstrip(".")
            if "=" not in line or not re.fullmatch(r"[\d+\-× =]+", line.strip()):
                continue
            sides = [eval(s.replace("×", "*")) for s in line.split("=")]  # digits and + - × only
            assert len(set(sides)) == 1, line
            checked += 1
    assert checked > 1000


def test_add_steps_with_carries():
    assert add_steps(758, 367) == [
        "ones: 8 + 7 = 15, write 5, carry 1",
        "tens: 5 + 6 + 1 = 12, write 2, carry 1",
        "hundreds: 7 + 3 + 1 = 11, write 1, carry 1",
        "thousands: write the carried 1",
    ]


def test_sub_steps_with_borrow():
    assert sub_steps(52, 17) == ["ones: 2 is less than 7, borrow 1, 12 - 7 = 5", "tens: 4 - 1 = 3"]


def test_mul_steps_by_place_value():
    assert mul_steps(47, 6) == [
        "split 47 by place value: 47 × 6 = 40 × 6 + 7 × 6",
        "40 × 6 = 240",
        "7 × 6 = 42",
        "add them: 240 + 42 = 282",
    ]


def test_conversation_styles():
    p = make_problem(random.Random(2), "add")
    think = conversation(p, think=True)
    direct = conversation(p, think=False)
    assert think[0]["content"] == SYSTEM_THINK and direct[0]["content"] == SYSTEM_DIRECT
    assert think[2]["content"].startswith("<think>") and "</think>" in think[2]["content"]
    assert direct[2]["content"] == f"The answer is {p.answer}."


def test_mix_has_both_styles():
    convs = list(iter_conversations(200, seed=3, think_ratio=0.75))
    thinking = sum(c[0]["content"] == SYSTEM_THINK for c in convs)
    assert 120 < thinking < 180


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<think>\n47 + 38 ... = 85.\n</think>\nThe answer is 85.", 85),
        ("The answer is 1203.", 1203),
        ("I think it's 12 or maybe 14", 14),
        ("no idea", None),
        ("<think>so 3 + 4 = 7.</think> The answer is 8.", 8),  # the final answer wins over steps
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


def test_split_thinking():
    assert split_thinking("<think>\nsteps\n</think>\nThe answer is 5.") == (
        "steps",
        "The answer is 5.",
    )
    assert split_thinking("The answer is 5.") == ("", "The answer is 5.")
    assert split_thinking("<think> still going") == ("still going", "")


def test_replies_fit_the_context(tmp_path):
    from babygpt.data.chat_format import render_conversation
    from babygpt.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.load("tokenizers/bpe32k.json")
    lengths = [len(render_conversation(c, tok, 10_000)[0]) for c in iter_conversations(300, seed=4)]
    assert max(lengths) < 512  # every worked solution fits in BabyGPT's 512-token context


def test_reasoning_eval_runs_and_scores(tiny_model):
    import torch

    from babygpt.config import ModelConfig
    from babygpt.eval.reasoning_eval import run
    from babygpt.model.gpt import GPT
    from babygpt.tokenizer.bpe import BPETokenizer

    tok = BPETokenizer.train("The answer is 12. <think> 3 + 4 = 7 </think> " * 20, 256 + 30 + 4)
    torch.manual_seed(0)
    model = GPT(
        ModelConfig(vocab_size=tok.vocab_size, block_size=512, n_layer=1, n_head=1, d_model=16)
    )
    report = run(model.eval(), tok, n_per_task=2)
    for mode in ("direct", "think"):
        assert set(report[mode]) == {"overall", "add", "sub", "mul", "word", "calc"}
        assert all(0 <= v <= 1 for v in report[mode].values())
    assert report["examples"] and "reply" in report["examples"][0]


def test_interleave_mixes_in_proportion_and_drains_all():
    from babygpt.data.reasoning import interleave

    out = list(interleave([(iter(["a"] * 300), 300), (iter(["b"] * 100), 100), (iter([]), 0)], 1))
    assert out.count("a") == 300 and out.count("b") == 100
    assert 15 < out[:100].count("b") < 40  # spread through, not all at the end


def test_identity_conversations_are_valid_chats():
    from babygpt.data import identity

    convs = list(identity.iter_conversations(3000, seed=3))
    for c in convs:
        assert c[0]["role"] == "system"
        assert [m["role"] for m in c[1:]] == ["user", "assistant"] * (len(c) // 2)
    assert any(len(c) >= 7 for c in convs)  # some multi-turn chats
    assert list(identity.iter_conversations(5, 1)) == list(identity.iter_conversations(5, 1))


def test_persona_answers_come_from_the_system_prompt():
    """Names and makers in replies match that chat's system prompt, so the model has to read it."""
    from babygpt.data import identity

    names_seen = set()
    for c in identity.iter_conversations(3000, seed=5):
        system = c[0]["content"]
        name = system.split("You are ", 1)[1].split(",", 1)[0]
        names_seen.add(name)
        for m in c[1:]:
            if m["role"] == "assistant":
                for other in identity.NAMES + ["BabyGPT"]:
                    if other != name:
                        assert f"I'm {other}" not in m["content"]
    assert "BabyGPT" in names_seen and len(names_seen) > 20  # many personas, BabyGPT among them


def test_system_prompt_reaches_some_ordinary_chats():
    import random

    from babygpt.data import identity

    rng = random.Random(0)
    chats = [
        identity.with_system_prompt([{"role": "user", "content": "hi"}], rng) for _ in range(400)
    ]
    with_prompt = sum(c[0]["role"] == "system" for c in chats)
    assert 150 < with_prompt < 250
    assert chats[0] is not None and all(c[-1]["content"] == "hi" for c in chats)
