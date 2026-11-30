import math
import random

import pytest
import torch

from babygpt.data.dpo_pairs import honesty_pairs, loop, qa_pairs, ramble
from babygpt.train.dpo import collate, dpo_loss


def test_dpo_loss_starts_at_log2_and_moves_with_preferences(tiny_model):
    rows = [([1, 2, 3, 4], [0, 0, 1, 1], [1, 2, 5, 6], [0, 0, 1, 1])] * 2
    x, m = collate(rows, pad_id=0, device="cpu")
    loss, acc = dpo_loss(tiny_model, tiny_model, x, m, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-5)  # policy == reference

    policy = __import__("copy").deepcopy(tiny_model).train()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    for _ in range(30):
        loss, acc = dpo_loss(policy, tiny_model, x, m, beta=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 and acc.item() == 1.0  # learned to prefer the chosen reply


def test_collate_puts_chosen_first_and_masks_padding():
    rows = [([1, 2, 3], [0, 1, 1], [1, 2], [0, 1])]
    x, m = collate(rows, pad_id=9, device="cpu")
    assert x.tolist() == [[1, 2, 3], [1, 2, 9]]
    assert m.tolist() == [[0, 1, 1], [0, 1, 0]]


def test_pair_makers():
    rng = random.Random(0)
    assert loop("It is red. It is round.", rng).count("It is") >= 4
    assert ramble("Short.", "Other text. More.").startswith("Short. Other text.")
    search = "<search>q</search><context>Tokyo: ...</context>Tokyo."
    chats = [
        [{"role": "user", "content": "a?"}, {"role": "assistant", "content": search}],
        [{"role": "user", "content": "b?"}, {"role": "assistant", "content": "Paris."}],
    ]
    pairs = list(qa_pairs(chats * 5, rng))
    for _prompt, chosen, rejected in pairs:
        assert chosen != rejected
        if "<search>" in chosen:  # same search and passage, only the final answer differs
            assert rejected.startswith("<search>q</search><context>Tokyo: ...</context>")
    not_found = "<search>q</search><context>x</context>I couldn't find that, so I'm not sure."
    honest = [[{"role": "user", "content": "q?"}, {"role": "assistant", "content": not_found}]]
    ((prompt, chosen, rejected),) = list(honesty_pairs(honest + chats, rng))
    assert "not sure" in chosen and "not sure" not in rejected
    assert rejected.startswith("<search>q</search><context>x</context>")
