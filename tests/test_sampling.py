import pytest
import torch

from babygpt.inference.sampling import generate


def test_generate_length(tiny_model):
    start = torch.randint(0, 64, (2, 5))
    out = generate(tiny_model, start, max_new_tokens=20)  # 25 tokens > block_size 16
    assert out.shape == (2, 25)
    assert torch.equal(out[:, :5], start)
    assert out.min() >= 0 and out.max() < 64


def test_temperature_zero_is_deterministic(tiny_model):
    start = torch.randint(0, 64, (1, 4))
    assert torch.equal(
        generate(tiny_model, start, 10, temperature=0),
        generate(tiny_model, start, 10, temperature=0),
    )


def test_top_1_equals_greedy(tiny_model):
    start = torch.randint(0, 64, (1, 4))
    greedy = generate(tiny_model, start, 10, temperature=0)
    top1 = generate(tiny_model, start, 10, temperature=1.0, top_k=1)
    assert torch.equal(greedy, top1)


def test_generator_makes_sampling_repeatable(tiny_model):
    start = torch.randint(0, 64, (1, 4))
    a = generate(tiny_model, start, 10, generator=torch.Generator().manual_seed(3))
    b = generate(tiny_model, start, 10, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def test_generate_restores_training_mode(tiny_model):
    tiny_model.train()
    generate(tiny_model, torch.zeros(1, 1, dtype=torch.long), 2)
    assert tiny_model.training


def test_negative_temperature_rejected(tiny_model):
    with pytest.raises(ValueError):
        generate(tiny_model, torch.zeros(1, 1, dtype=torch.long), 2, temperature=-1)
