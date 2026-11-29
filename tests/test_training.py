import csv
import json
import math
import string

import numpy as np
import pytest
import torch

from babygpt.config import config_from_dict
from babygpt.model.gpt import GPT
from babygpt.train import checkpoint
from babygpt.train.optim import param_groups
from babygpt.train.pretrain import train
from babygpt.train.schedule import get_lr


def test_lr_schedule():
    kw = dict(lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    lrs = [get_lr(s, **kw) for s in range(101)]
    assert lrs[0] == pytest.approx(1e-4)  # lr / warmup_steps
    assert lrs[9] == pytest.approx(1e-3)  # end of warmup reaches the peak
    assert lrs[10] == pytest.approx(1e-3)
    assert lrs[100] == pytest.approx(1e-4)  # ends at the floor
    assert all(a < b for a, b in zip(lrs[:9], lrs[1:10], strict=True))  # rises during warmup
    assert all(a >= b for a, b in zip(lrs[10:-1], lrs[11:], strict=True))  # never rises after


def test_decay_groups(tiny_model):
    decay, no_decay = param_groups(tiny_model, weight_decay=0.1)
    params = list(tiny_model.parameters())
    grouped = decay["params"] + no_decay["params"]
    assert len(grouped) == len(params)
    assert {id(p) for p in grouped} == {id(p) for p in params}
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])


@pytest.fixture
def toy_dataset(tmp_path):
    """Random tokens over a 64-character vocab, laid out like a prepared dataset."""
    rng = np.random.default_rng(0)
    ds = tmp_path / "data" / "toy"
    ds.mkdir(parents=True)
    rng.integers(0, 64, 2000, dtype=np.uint16).tofile(ds / "train.bin")
    rng.integers(0, 64, 500, dtype=np.uint16).tofile(ds / "val.bin")
    chars = list(string.ascii_letters + string.digits + " \n")  # 64 unique characters
    (ds / "meta.json").write_text(
        json.dumps({"tokenizer": "char", "chars": chars, "vocab_size": 64})
    )
    return tmp_path


def toy_config(root, **train_overrides):
    train_cfg = {
        "dataset": "toy",
        "out_dir": str(root / "out"),
        "batch_size": 4,
        "grad_accum_steps": 2,
        "max_steps": 20,
        "warmup_steps": 2,
        "eval_interval": 10,
        "eval_steps": 2,
        "log_interval": 5,
        "device": "cpu",
        "dtype": "float32",
        **train_overrides,
    }
    model_cfg = {"vocab_size": 64, "block_size": 16, "n_layer": 2, "n_head": 2, "d_model": 32}
    return config_from_dict({"model": model_cfg, "train": train_cfg})


def test_train_smoke(toy_dataset):
    result = train(toy_config(toy_dataset), data_dir=toy_dataset / "data", log=lambda _: None)
    assert math.isfinite(result["val_loss"])
    out = toy_dataset / "out"
    rows = list(csv.DictReader((out / "log.csv").open()))
    assert [int(r["step"]) for r in rows] == [0, 10, 20]
    assert "===== step 20" in (out / "samples.txt").read_text()

    ckpt = checkpoint.load(result["checkpoint"])
    assert ckpt["step"] == 20
    model = GPT(config_from_dict(ckpt["config"]).model)
    model.load_state_dict(ckpt["model"])  # checkpoint loads back into a fresh model

    best = checkpoint.load(result["best_checkpoint"])
    val_losses = [float(r["val_loss"]) for r in rows]
    assert best["val_loss"] == pytest.approx(min(val_losses), abs=1e-4)
    assert result["best_val_loss"] == best["val_loss"]


def test_train_is_repeatable(toy_dataset):
    a = train(
        toy_config(toy_dataset, out_dir=str(toy_dataset / "a")),
        toy_dataset / "data",
        lambda _: None,
    )
    b = train(
        toy_config(toy_dataset, out_dir=str(toy_dataset / "b")),
        toy_dataset / "data",
        lambda _: None,
    )
    assert a["val_loss"] == b["val_loss"]


def test_train_rejects_vocab_too_small(toy_dataset):
    cfg = toy_config(toy_dataset)
    cfg.model.vocab_size = 32  # dataset uses 64 tokens
    with pytest.raises(ValueError, match="vocab_size"):
        train(cfg, toy_dataset / "data", lambda _: None)


def test_checkpoint_resume_exact(toy_dataset):
    """20 straight steps == 10 steps, 'disconnect', resume, 10 more steps."""
    data = toy_dataset / "data"
    quiet = lambda _: None  # noqa: E731
    straight = train(toy_config(toy_dataset, out_dir=str(toy_dataset / "a")), data, quiet)

    cfg_b = toy_config(toy_dataset, out_dir=str(toy_dataset / "b"))
    stopped = train(cfg_b, data, quiet, stop_at=10)
    assert stopped["stopped_at"] == 10
    resumed = train(cfg_b, data, quiet, resume=True)

    assert resumed["val_loss"] == straight["val_loss"]
    a = checkpoint.load(straight["checkpoint"])["model"]
    b = checkpoint.load(resumed["checkpoint"])["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = list(csv.DictReader((toy_dataset / "b" / "log.csv").open()))
    assert [int(r["step"]) for r in rows] == [0, 10, 20]  # log continues, no duplicates


def test_grad_accumulation_equivalence(tiny_config):
    torch.manual_seed(0)
    model = GPT(tiny_config)
    x = torch.randint(0, 64, (8, 16))
    y = torch.randint(0, 64, (8, 16))

    _, loss = model(x, y)
    loss.backward()
    big = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()

    for i in range(4):  # 4 micro-batches of 2, each loss scaled by 1/4
        _, loss = model(x[2 * i : 2 * i + 2], y[2 * i : 2 * i + 2])
        (loss / 4).backward()
    for n, p in model.named_parameters():
        assert torch.allclose(p.grad, big[n], atol=1e-6), n


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_bf16_step(tiny_config):
    model = GPT(tiny_config).cuda()
    x = torch.randint(0, 64, (4, 16), device="cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        _, loss = model(x, x)
    assert torch.isfinite(loss)


def test_init_from_checkpoint(toy_dataset):
    data, quiet = toy_dataset / "data", lambda _: None
    first = train(toy_config(toy_dataset, out_dir=str(toy_dataset / "a")), data, quiet)
    cont = train(
        toy_config(
            toy_dataset,
            out_dir=str(toy_dataset / "b"),
            max_steps=2,
            warmup_steps=1,
            eval_interval=1,
        ),
        data,
        quiet,
        init=first["best_checkpoint"],
    )
    rows = list(csv.DictReader((toy_dataset / "b" / "log.csv").open()))
    # step 0 of the continued run already has the first run's (better than random) loss
    assert float(rows[0]["val_loss"]) == pytest.approx(first["best_val_loss"], abs=1e-4)
    assert math.isfinite(cont["val_loss"])
