"""v2 training pieces: Muon + AdamW, the WSD schedule, and the time limit."""

import json

import pytest
import torch

from babygpt.config import ConfigError, TrainConfig
from babygpt.train import checkpoint
from babygpt.train.optim import MuonAdamW, muon_groups, zeropower_newton_schulz
from babygpt.train.pretrain import train
from babygpt.train.schedule import get_lr, set_lr
from tests.test_training import toy_config, toy_dataset  # noqa: F401  (fixture)

MUON = dict(optimizer="muon", muon_lr=0.02, lr=3e-3, min_lr=3e-5, schedule="wsd", decay_steps=8)


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (48, 48)])
def test_newton_schulz_is_nearly_orthogonal(shape):
    torch.manual_seed(0)
    s = torch.linalg.svdvals(zeropower_newton_schulz(torch.randn(*shape)))
    assert 0.6 < s.min() and s.max() < 1.25  # all directions roughly the same size


def test_muon_groups_cover_every_parameter_once(tiny_model):
    groups = muon_groups(tiny_model, TrainConfig(**{k: MUON[k] for k in ("optimizer",)}))
    grouped = [p for g in groups for p in g["params"]]
    assert len(grouped) == len({id(p) for p in grouped}) == len(list(tiny_model.parameters()))
    names = {id(p): n for n, p in tiny_model.named_parameters()}
    muon = [names[id(p)] for p in groups[0]["params"]]
    assert muon and all(n.startswith("blocks.") and n.endswith("weight") for n in muon)
    assert "wte.weight" in {names[id(p)] for p in groups[1]["params"]}  # embeddings: AdamW


def test_muon_overfits_one_batch(tiny_config):
    from babygpt.model.gpt import GPT

    torch.manual_seed(0)
    model = GPT(tiny_config)
    opt = MuonAdamW(muon_groups(model, TrainConfig(optimizer="muon", lr=3e-3)))
    x, y = torch.randint(0, 64, (4, 16)), torch.randint(0, 64, (4, 16))
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


def test_set_lr_scales_each_group_from_its_own_peak():
    p1, p2 = torch.nn.Parameter(torch.zeros(2, 2)), torch.nn.Parameter(torch.zeros(2))
    opt = MuonAdamW([dict(params=[p1], muon=True, base_lr=0.02), dict(params=[p2], base_lr=3e-3)])
    set_lr(opt, 1.5e-3, peak=3e-3)  # half the peak
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([0.01, 1.5e-3])


def test_wsd_schedule():
    kw = dict(lr=1e-3, min_lr=1e-5, warmup_steps=10, max_steps=100, schedule="wsd")
    lrs = [get_lr(s, decay_steps=20, **kw) for s in range(101)]
    assert lrs[9] == lrs[50] == lrs[80] == pytest.approx(1e-3)  # stable phase
    assert all(a >= b for a, b in zip(lrs[80:], lrs[81:], strict=False))  # then decays
    assert lrs[99] < 3e-4 and lrs[100] == pytest.approx(1e-5)
    assert get_lr(99, decay_steps=0, **kw) == pytest.approx(1e-3)  # no decay: stays at peak
    assert get_lr(5, decay_steps=500, **{**kw, "max_steps": 6, "warmup_steps": 0}) < 1e-3


@pytest.mark.parametrize(
    "bad", [dict(optimizer="sgd"), dict(schedule="step"), dict(decay_steps=-1), dict(muon_lr=0.0)]
)
def test_bad_training_settings_fail(bad):
    with pytest.raises(ConfigError):
        TrainConfig(**bad)


def test_muon_run_resumes_exactly(toy_dataset):  # noqa: F811
    data, quiet = toy_dataset / "data", (lambda _: None)
    straight = train(toy_config(toy_dataset, out_dir=str(toy_dataset / "a"), **MUON), data, quiet)
    cfg = toy_config(toy_dataset, out_dir=str(toy_dataset / "b"), **MUON)
    assert train(cfg, data, quiet, stop_at=10)["stopped_at"] == 10
    resumed = train(cfg, data, quiet, resume=True)
    assert resumed["val_loss"] == straight["val_loss"]


def test_time_limit_saves_and_resumes(toy_dataset):  # noqa: F811
    data, quiet = toy_dataset / "data", (lambda _: None)
    straight = train(toy_config(toy_dataset, out_dir=str(toy_dataset / "a"), **MUON), data, quiet)
    out = toy_dataset / "b"
    cfg = toy_config(toy_dataset, out_dir=str(out), **MUON)
    paused = train(cfg, data, quiet, hours=1e-9)  # out of time after the first step
    assert paused["stopped_at"] == 1 and not (out / "done.json").exists()
    assert checkpoint.load(out / "latest.pt")["step"] == 1
    resumed = train(cfg, data, quiet, resume=True, hours=1.0)
    assert json.loads((out / "done.json").read_text())["step"] == 20
    a = checkpoint.load(straight["checkpoint"])["model"]
    b = checkpoint.load(resumed["checkpoint"])["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
