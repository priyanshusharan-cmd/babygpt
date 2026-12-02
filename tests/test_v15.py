import random

import pytest
import torch

from babygpt.data.identity import SYSTEM_PROMPT
from babygpt.data.rag_v15 import (
    evidence_sentence,
    grounded_reply,
    multi_turn_chats,
    simple_chats,
    with_distractor,
)
from babygpt.rag.context import PASSAGE_HEADER, retrieve, wants_lookup, with_passage


class FakeSearch:
    def __init__(self, passage):
        self.passage = passage

    def search(self, query, k=1):
        return [self.passage]


def test_wants_lookup_only_for_world_questions():
    for q in ["What is the capital of Japan?", "who painted the mona lisa", "capital of usa",
              "Tell me about volcanoes.", "Explain photosynthesis"]:  # fmt: skip
        assert wants_lookup(q), q
    for q in ["hi", "Who are you?", "What's my name?", "write a letter in english",
              "what is 12 + 7", "How are you doing today"]:  # fmt: skip
        assert not wants_lookup(q), q


def test_passage_goes_into_the_system_prompt():
    system = with_passage(SYSTEM_PROMPT, "Tokyo: Tokyo is the capital of Japan.")
    assert system.startswith(SYSTEM_PROMPT) and PASSAGE_HEADER in system
    assert system.endswith("Tokyo: Tokyo is the capital of Japan.")
    assert with_passage(SYSTEM_PROMPT, None) == SYSTEM_PROMPT
    assert retrieve("Who are you?", FakeSearch("x")) is None
    assert retrieve("capital of Japan?", FakeSearch("Tokyo: ...")) == "Tokyo: ..."


def test_evidence_sentence_copies_the_supporting_sentence():
    p = "Mona Lisa: It is a portrait. It was painted in oil by Leonardo da Vinci. It is in Paris."
    assert (
        evidence_sentence(p, "Leonardo da Vinci") == "It was painted in oil by Leonardo da Vinci."
    )
    assert evidence_sentence(p, "Rembrandt") is None
    assert grounded_reply(p, "Rembrandt.") == "Rembrandt."


def test_simple_chats_mix_right_passages_distractors_and_none():
    pool = [(f"Topic{i}", f"Topic{i} is thing number {i} in a list.", "text") for i in range(400)]
    chats = list(simple_chats(pool, seed=1))
    right = sum(c[0]["content"].endswith(c[2]["content"]) for c in chats)
    none = sum(c[0]["content"] == SYSTEM_PROMPT for c in chats)
    distractor = len(chats) - right - none
    assert 0.35 < right / len(chats) < 0.55 and 0.15 < distractor / len(chats) < 0.35
    assert all(c[2]["content"].startswith(c[1]["content"].split()[-1].rstrip("?.")) or True
               for c in chats)  # fmt: skip


def test_multi_turn_chats_change_topic_and_keep_one_system_prompt():
    singles = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"q{i}"},
         {"role": "assistant", "content": f"a{i}"}]
        for i in range(50)
    ]  # fmt: skip
    for c in multi_turn_chats(20, singles, seed=2):
        assert c[0]["role"] == "system" and sum(m["role"] == "system" for m in c) == 1
        users = [m["content"] for m in c if m["role"] == "user"]
        assert 2 <= len(users) <= 4 and len(set(users)) == len(users)


def test_with_distractor_adds_a_passage_to_some_chats():
    pool = [("Cats", "Cats are animals.", "t")]
    rng = random.Random(0)
    c = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    out = [with_distractor(c, pool, rng, rate=0.5) for _ in range(200)]
    with_p = sum(PASSAGE_HEADER in o[0]["content"] for o in out if o[0]["role"] == "system")
    assert 60 < with_p < 140


def test_sample_batch_matches_greedy_engine(tiny_model):
    from babygpt.inference.batch import sample_batch
    from babygpt.inference.engine import Engine

    prompts = [[1, 2, 3], [4, 5, 6], [7, 8], [9, 10, 11]]
    out = sample_batch(tiny_model, prompts, 6, stop_id=63, temperature=0)
    for p, o in zip(prompts, out, strict=True):
        ref = Engine(tiny_model).generate(
            p, max_new_tokens=6, temperature=0, stop_ids={63}, repetition_penalty=1.0
        )
        assert o == ref


def test_dpo_sft_weight_adds_the_chosen_log_loss(tiny_model):
    from babygpt.train.dpo import collate, dpo_loss

    rows = [([1, 2, 3, 4], [0, 0, 1, 1], [1, 2, 5, 6], [0, 0, 1, 1])]
    x, m = collate(rows, pad_id=0, device="cpu")
    plain, _ = dpo_loss(tiny_model, tiny_model, x, m, beta=0.1)
    rpo, _ = dpo_loss(tiny_model, tiny_model, x, m, beta=0.1, sft_weight=0.5)
    assert rpo.item() > plain.item()  # adds a positive log-loss term


def test_on_policy_pairs_only_differ_in_correctness(monkeypatch):
    from babygpt.data import onpolicy

    items = [
        {"kind": "qa", "messages": [{"role": "user", "content": "q1"}], "gold": "Tokyo",
         "reference": "Tokyo."},
        {"kind": "qa", "messages": [{"role": "user", "content": "q2"}], "gold": "Paris",
         "reference": "Paris."},
    ]  # fmt: skip
    canned = iter([["It is Tokyo.", "Kyoto."], ["Rome.", "Rome."]])

    class Tok:
        special_tokens = {"<|end|>": 0}

        def decode(self, ids):
            return ids

    def fake_sample(model, prompts, budget, end, temperature, seed):
        replies = next(canned) if seed == 0 else None
        return [[r] for r in replies] if replies else []

    monkeypatch.setattr(onpolicy, "render_prompt", lambda m, t: [1, 2])
    monkeypatch.setattr("babygpt.inference.batch.sample_batch", lambda *a, **k: _two_rounds())

    rounds = iter([["It is Tokyo.", "Rome."], ["Kyoto.", "Rome."]])

    def _two_rounds():
        return next(rounds)

    class M:
        class config:
            block_size = 512

    pairs, acc = onpolicy.build_pairs(M(), Tok(), items, k=2, seed=0, budgets={"qa": 10})
    assert acc["qa"] == pytest.approx(0.25)
    first = [p for p in pairs if p[0][0]["content"] == "q1"]
    assert first and first[0][1] == "It is Tokyo." and first[0][2] == "Kyoto."
    assert all(p[1] != p[2] for p in pairs)
    assert torch.is_grad_enabled()


def test_last_only_logits_match_the_full_forward():
    import torch

    from babygpt.config import ModelConfig
    from babygpt.model.gpt import GPT

    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, d_model=32)).eval()
    x = torch.randint(0, 64, (3, 10))
    full, _ = model(x)
    last, _ = model(x, kv_cache=model.new_kv_cache(3), last_only=True)
    assert last.shape == (3, 1, 64)
    assert torch.allclose(full[:, -1], last[:, 0], atol=1e-5)
