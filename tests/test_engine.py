import pytest
import torch

from babygpt.inference.engine import Engine, sample_next
from babygpt.inference.sampling import generate


def test_kv_cache_matches_full(tiny_model):
    x = torch.randint(0, 64, (1, 12))
    full, _ = tiny_model(x)
    cache = tiny_model.new_kv_cache(batch_size=1)
    steps = [tiny_model(x[:, t : t + 1], kv_cache=cache)[0] for t in range(12)]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-4)


def test_kv_cache_chunked_matches_full(tiny_model):
    # prompt of 5, then a chunk of 4 (uses the masked path), then single tokens
    x = torch.randint(0, 64, (1, 12))
    full, _ = tiny_model(x)
    cache = tiny_model.new_kv_cache(batch_size=1)
    parts = [tiny_model(x[:, :5], kv_cache=cache)[0], tiny_model(x[:, 5:9], kv_cache=cache)[0]]
    parts += [tiny_model(x[:, t : t + 1], kv_cache=cache)[0] for t in range(9, 12)]
    assert torch.allclose(full, torch.cat(parts, dim=1), atol=1e-4)


def test_kv_cache_rejects_overflow(tiny_model):
    cache = tiny_model.new_kv_cache()
    tiny_model(torch.randint(0, 64, (1, 16)), kv_cache=cache)
    with pytest.raises(ValueError):
        tiny_model(torch.randint(0, 64, (1, 1)), kv_cache=cache)


def test_greedy_same_with_cache(tiny_model):
    prompt = torch.randint(0, 64, (1, 4))
    slow = generate(tiny_model, prompt, 10, temperature=0)[0, 4:].tolist()
    fast = Engine(tiny_model).generate(
        prompt[0].tolist(), max_new_tokens=10, temperature=0, repetition_penalty=1.0
    )
    assert fast == slow


def test_temperature_zero_is_greedy():
    logits = torch.tensor([0.1, 2.0, -1.0, 1.5])
    assert sample_next(logits, temperature=0) == 1


def test_top_k_respected():
    torch.manual_seed(0)
    logits = torch.randn(100)
    allowed = set(torch.topk(logits, 5).indices.tolist())
    gen = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, temperature=1.0, top_k=5, generator=gen) for _ in range(1000)}
    assert picks <= allowed


def test_top_p_respected():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    gen = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, 1.0, None, top_p=0.7, generator=gen) for _ in range(500)}
    assert picks <= {0, 1}  # 0.5 + 0.3 already covers 0.7
    assert {sample_next(logits, 1.0, None, top_p=0.01, generator=gen) for _ in range(50)} == {0}


def test_repetition_penalty_discourages_repeats():
    logits = torch.tensor([2.0, 1.9])
    assert sample_next(logits, temperature=0, repetition_penalty=1.0) == 0
    assert sample_next(logits, temperature=0, repetition_penalty=1.5, recent_ids=[0]) == 1


def test_stop_token(tiny_model):
    prompt = [1, 2, 3]
    first = Engine(tiny_model).generate(
        prompt, max_new_tokens=1, temperature=0, repetition_penalty=1.0
    )[0]
    out = Engine(tiny_model).generate(
        prompt, max_new_tokens=10, temperature=0, repetition_penalty=1.0, stop_ids={first}
    )
    assert out == []  # stopped at once, and the stop token itself is not returned


def test_context_overflow(tiny_model):
    engine = Engine(tiny_model)
    long_prompt = list(range(40))  # longer than block_size 16
    out = engine.generate([t % 64 for t in long_prompt], max_new_tokens=30, temperature=0.8, seed=1)
    assert len(out) == 30  # trimmed the prompt and slid the window instead of crashing


def test_top5_probs_valid(tiny_model):
    events = list(Engine(tiny_model).stream([1, 2, 3], max_new_tokens=5, seed=0))
    for e in events:
        probs = [p for _, p in e.alternatives]
        assert len(probs) == 5
        assert probs == sorted(probs, reverse=True)
        assert all(0 <= p <= 1 for p in probs) and sum(probs) <= 1 + 1e-6


def test_seed_makes_stream_repeatable(tiny_model):
    a = Engine(tiny_model).generate([5, 6], max_new_tokens=8, seed=42)
    b = Engine(tiny_model).generate([5, 6], max_new_tokens=8, seed=42)
    assert a == b


def test_repetition_penalty_ignores_prompt_tokens(tiny_model):
    """Copying from the prompt is allowed: the penalty only sees the model's own tokens."""
    prompt = [5, 6, 7, 8]
    plain = Engine(tiny_model).generate(prompt, max_new_tokens=1, temperature=0)
    penalised = Engine(tiny_model).generate(
        prompt, max_new_tokens=1, temperature=0, repetition_penalty=100.0
    )
    assert plain == penalised  # nothing generated yet, so nothing to penalise
