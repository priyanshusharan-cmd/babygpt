import dataclasses
import math

import pytest
import torch

from babygpt.config import ModelConfig, load_config
from babygpt.model.attention import manual_attention
from babygpt.model.gpt import GPT


def expected_params(cfg: ModelConfig) -> int:
    """Parameter count with biases, tied embeddings and learned positions."""
    d, L = cfg.d_model, cfg.n_layer
    per_block = 12 * d * d + 13 * d  # attention 4d² + MLP 8d², plus biases and 2 LayerNorms
    return cfg.vocab_size * d + cfg.block_size * d + L * per_block + 2 * d  # + final LayerNorm


def test_forward_shapes(tiny_model, tiny_config):
    x = torch.randint(0, 64, (3, 16))
    logits, loss = tiny_model(x, x)
    assert logits.shape == (3, 16, tiny_config.vocab_size)
    assert loss.dim() == 0


def test_forward_without_targets_has_no_loss(tiny_model):
    _, loss = tiny_model(torch.randint(0, 64, (1, 5)))
    assert loss is None


def test_rejects_sequence_longer_than_context(tiny_model):
    with pytest.raises(ValueError, match="block_size"):
        tiny_model(torch.randint(0, 64, (1, 17)))


def test_param_count(tiny_model, tiny_config):
    assert tiny_model.num_params() == expected_params(tiny_config)


def test_shakespeare_model_is_about_10_7m(configs_dir):
    cfg = load_config(configs_dir / "shakespeare_char.yaml").model
    assert expected_params(cfg) == GPT(cfg).num_params() == 10_770_816


def test_weight_tying(tiny_model):
    assert tiny_model.lm_head.weight is tiny_model.wte.weight


@pytest.mark.parametrize("training", [False, True])
def test_manual_attention_matches_fused(training):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 10, 8) for _ in range(3))
    ours = manual_attention(q, k, v, dropout_p=0.0, training=training)
    fused = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, fused, atol=1e-5)


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "manual"])
def test_causality(tiny_config, fused):
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(tiny_config, fused_attention=fused)).eval()
    x = torch.randint(0, 64, (1, 16))
    a, _ = model(x)
    x2 = x.clone()
    x2[0, 10] = (x2[0, 10] + 1) % 64  # change token 10
    b, _ = model(x2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)  # the past can't notice
    assert not torch.allclose(a[:, 10:], b[:, 10:])  # position 10 onward must


def test_fused_and_manual_models_agree(tiny_config):
    torch.manual_seed(0)
    fused = GPT(tiny_config).eval()
    manual = GPT(dataclasses.replace(tiny_config, fused_attention=False)).eval()
    manual.load_state_dict(fused.state_dict())
    x = torch.randint(0, 64, (2, 16))
    assert torch.allclose(fused(x)[0], manual(x)[0], atol=1e-5)


def test_init_loss(tiny_model):
    torch.manual_seed(1)
    x = torch.randint(0, 64, (8, 16))
    y = torch.randint(0, 64, (8, 16))
    _, loss = tiny_model(x, y)
    assert abs(loss.item() - math.log(64)) < 0.3  # ln(64) ≈ 4.16


def test_gradients_flow(tiny_config):
    torch.manual_seed(0)
    model = GPT(tiny_config)
    x = torch.randint(0, 64, (4, 16))
    _, loss = model(x, torch.roll(x, -1, dims=1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has a non-finite gradient"
        assert p.grad.abs().sum() > 0, f"{name} has an all-zero gradient"


def test_overfit_one_batch(tiny_config):
    torch.manual_seed(0)
    model = GPT(tiny_config)
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5, f"could not memorize one batch, loss {loss.item():.3f}"
