"""The v2 architecture: RoPE, RMSNorm, SwiGLU, grouped-query attention, QK-norm."""

import dataclasses
import math

import pytest
import torch

from babygpt.config import ConfigError, ModelConfig
from babygpt.model.attention import RMSNorm, apply_rope, rope_tables
from babygpt.model.gpt import GPT

V2 = dict(pos_emb="rope", norm="rmsnorm", mlp="swiglu", qk_norm=True, bias=False)


@pytest.fixture
def v2_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64, block_size=16, n_layer=2, n_head=4, n_kv_head=2, d_model=32, **V2
    )


@pytest.fixture
def v2_model(v2_config) -> GPT:
    torch.manual_seed(0)
    return GPT(v2_config).eval()


def test_v2_125m_param_count():
    cfg = ModelConfig(
        vocab_size=32768, block_size=1024, n_layer=30, n_head=9, n_kv_head=3, d_model=576, **V2
    )
    assert cfg.mlp_hidden == 1536
    assert GPT(cfg).num_params() == 125_081_664


def test_no_position_embedding_and_rope_not_saved(v2_model):
    assert not hasattr(v2_model, "wpe")
    assert not any("rope" in k for k in v2_model.state_dict())


def test_context_can_grow_between_stages(v2_config, v2_model):
    """Weights trained at 16 tokens load into a 32-token model and give the same logits."""
    longer = GPT(dataclasses.replace(v2_config, block_size=32)).eval()
    longer.load_state_dict(v2_model.state_dict())
    x = torch.randint(0, 64, (1, 16))
    assert torch.allclose(v2_model(x)[0], longer(x)[0], atol=1e-5)
    longer(torch.randint(0, 64, (1, 32)))  # and the longer context works


def test_init_loss(v2_model):
    torch.manual_seed(1)
    x, y = torch.randint(0, 64, (8, 16)), torch.randint(0, 64, (8, 16))
    assert abs(v2_model(x, y)[1].item() - math.log(64)) < 0.3


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "manual"])
def test_causality(v2_config, fused):
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(v2_config, fused_attention=fused)).eval()
    x = torch.randint(0, 64, (1, 16))
    x2 = x.clone()
    x2[0, 10] = (x2[0, 10] + 1) % 64
    a, b = model(x)[0], model(x2)[0]
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_fused_and_manual_agree(v2_config, v2_model):
    manual = GPT(dataclasses.replace(v2_config, fused_attention=False)).eval()
    manual.load_state_dict(v2_model.state_dict())
    x = torch.randint(0, 64, (2, 16))
    assert torch.allclose(v2_model(x)[0], manual(x)[0], atol=1e-5)


def test_kv_cache_matches_full_forward(v2_model):
    x = torch.randint(0, 64, (1, 12))
    full, _ = v2_model(x)
    cache = v2_model.new_kv_cache(1)
    assert cache.k[0].shape[1] == 2  # the cache holds only the key/value heads
    # A 5-token prompt, then one token at a time, then a 3-token chunk after the prefix.
    parts = [x[:, :5], *[x[:, t : t + 1] for t in range(5, 9)], x[:, 9:]]
    steps = [v2_model(p, kv_cache=cache)[0] for p in parts]
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-4)


def test_gqa_equals_mha_with_repeated_kv_heads(v2_config, v2_model):
    """Grouped-query attention is ordinary attention where groups share key/value heads."""
    mha = GPT(dataclasses.replace(v2_config, n_kv_head=4)).eval()
    state = v2_model.state_dict()
    hd, nh = v2_config.head_dim, v2_config.n_head
    for name, w in list(state.items()):
        if name.endswith("attn.qkv.weight"):
            q, k, v = w.split([nh * hd, 2 * hd, 2 * hd])
            rep = lambda t: t.view(2, hd, -1).repeat_interleave(2, dim=0).reshape(nh * hd, -1)  # noqa: E731
            state[name] = torch.cat([q, rep(k), rep(v)])
    mha.load_state_dict(state)
    x = torch.randint(0, 64, (2, 16))
    assert torch.allclose(v2_model(x)[0], mha(x)[0], atol=1e-5)


def test_rope_depends_only_on_relative_position():
    cfg = ModelConfig(vocab_size=8, block_size=32, n_head=1, d_model=8, pos_emb="rope")
    cos, sin = rope_tables(cfg)
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(i, j):
        qi = apply_rope(q, cos[i : i + 1], sin[i : i + 1])
        kj = apply_rope(k, cos[j : j + 1], sin[j : j + 1])
        return (qi * kj).sum().item()

    assert score(5, 2) == pytest.approx(score(20, 17), abs=1e-5)


def test_rmsnorm_float16_input_does_not_overflow():
    x = torch.full((2, 8), 300.0, dtype=torch.float16)  # 300² overflows float16
    y = RMSNorm(8)(x)
    assert y.dtype == torch.float16 and torch.allclose(y.float(), torch.ones(2, 8))


def test_gradients_flow_and_overfit(v2_config):
    torch.manual_seed(0)
    model = GPT(v2_config)
    x, y = torch.randint(0, 64, (4, 16)), torch.randint(0, 64, (4, 16))
    model(x, y)[1].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"{name} got no gradient"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


@pytest.mark.parametrize(
    "bad",
    [
        dict(n_kv_head=3),  # 4 query heads can't be split into 3 groups
        dict(pos_emb="alibi"),
        dict(norm="batchnorm"),
        dict(mlp="relu"),
        dict(n_kv_head=-1),
        dict(rope_theta=0.0),
    ],
)
def test_bad_v2_settings_fail(bad):
    with pytest.raises(ConfigError):
        ModelConfig(vocab_size=64, block_size=16, n_head=4, d_model=32, **bad)
