"""Two-process DDP runs on CPU (gloo backend), launched with torchrun like a real 2-GPU run."""

import csv
import json
import os
import socket
import string
import subprocess
import sys
import textwrap

import numpy as np

from babygpt.train import checkpoint
from babygpt.train.distributed import split_batch


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torchrun(*args, cwd):
    # Rendezvous on 127.0.0.1 rather than the machine's hostname, which may not resolve.
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc_per_node", "2"]
    cmd += ["--master_addr", "127.0.0.1", "--master_port", str(_free_port())]
    env = {**os.environ, "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo"}
    result = subprocess.run(
        [*cmd, *args], cwd=cwd, capture_output=True, text=True, timeout=300, env=env
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    return result.stdout


def test_split_batch_keeps_the_total():
    assert split_batch(16, 8, 2) == (16, 4)  # fewer accumulation steps per GPU
    assert split_batch(32, 1, 2) == (16, 1)  # or a smaller micro-batch
    assert split_batch(32, 1, 1) == (32, 1)
    for batch, accum, world in [(3, 1, 2), (16, 8, 3), (32, 1, 3), (16, 8, 5), (16, 8, 6)]:
        b, a = split_batch(batch, accum, world)
        total = batch * accum
        assert total <= b * a * world < total + b * world  # close to the same total batch


def test_ddp_gradients_match_one_process(tmp_path):
    """Two processes on half a batch each must produce the full batch's gradient."""
    script = tmp_path / "grad_check.py"
    script.write_text(
        textwrap.dedent(
            """
            import torch
            from babygpt.config import ModelConfig
            from babygpt.model.gpt import GPT
            from babygpt.train import distributed as ddp

            d = ddp.setup("cpu")
            cfg = ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, d_model=32,
                              dropout=0.0)
            torch.manual_seed(0)
            model = GPT(cfg)
            ref = GPT(cfg)
            ref.load_state_dict(model.state_dict())
            x = torch.randint(0, 64, (8, 16), generator=torch.Generator().manual_seed(1))
            y = torch.randint(0, 64, (8, 16), generator=torch.Generator().manual_seed(2))
            wrapped = ddp.wrap(d, model)
            half = slice(d.rank * 4, d.rank * 4 + 4)
            wrapped(x[half], y[half])[1].backward()
            if d.main:
                ref(x, y)[1].backward()
                worst = max(
                    (a.grad - b.grad).abs().max().item()
                    for a, b in zip(model.parameters(), ref.parameters())
                )
                print(f"max grad diff {worst:.2e}")
                assert worst < 1e-5, worst
            ddp.cleanup(d)
            """
        )
    )
    out = torchrun(str(script), cwd=tmp_path)
    assert "max grad diff" in out


def _toy_run(tmp_path):
    rng = np.random.default_rng(0)
    ds = tmp_path / "data" / "toy"
    ds.mkdir(parents=True)
    rng.integers(0, 64, 4000, dtype=np.uint16).tofile(ds / "train.bin")
    rng.integers(0, 64, 1000, dtype=np.uint16).tofile(ds / "val.bin")
    chars = list(string.ascii_letters + string.digits + " \n")  # 64 characters
    (ds / "meta.json").write_text(
        json.dumps({"tokenizer": "char", "chars": chars, "vocab_size": 64})
    )
    cfg = {
        "model": {"vocab_size": 64, "block_size": 16, "n_layer": 2, "n_head": 2, "d_model": 32},
        "train": {
            "dataset": "toy",
            "out_dir": str(tmp_path / "out"),
            "batch_size": 4,
            "grad_accum_steps": 2,
            "max_steps": 20,
            "warmup_steps": 2,
            "eval_interval": 10,
            "eval_steps": 2,
            "log_interval": 5,
            "device": "cpu",
            "dtype": "float32",
        },
    }
    path = tmp_path / "toy.yaml"
    path.write_text(json.dumps(cfg))  # JSON is valid YAML
    return path


def test_ddp_pretrain_runs_and_resumes(tmp_path):
    cfg = _toy_run(tmp_path)
    args = ["-m", "babygpt.train.pretrain", "--config", str(cfg), "--data-dir", "data"]
    out = torchrun(*args, cwd=tmp_path)
    assert "x 2 GPUs" in out and out.count("BabyGPT") == 1  # only the main process logs
    torchrun(*args, "--max-steps", "30", "--resume", cwd=tmp_path)

    rows = list(csv.DictReader((tmp_path / "out" / "log.csv").open()))
    assert [int(r["step"]) for r in rows] == [0, 10, 20, 30]
    state = checkpoint.load(tmp_path / "out" / "latest.pt")
    assert state["step"] == 30 and len(state["batch_gen_all"]) == 2
    a, b = state["batch_gen_all"]
    assert not (a == b).all()  # each process drew its own batches


def test_ddp_sft_learns_and_saves(tmp_path):
    import torch

    from babygpt.config import config_from_dict
    from babygpt.data.prepare_sft import prepare
    from babygpt.model.gpt import GPT
    from babygpt.tokenizer.bpe import BPETokenizer

    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    tok = BPETokenizer.train("Hi there. Hello! How are you? " * 20, vocab_size=256 + 20 + 4)
    sft_dir = tmp_path / "data" / "sft"
    prepare([chat] * 40, tok, sft_dir, max_len=33, val_percent=0)
    for kind in ("tokens.bin", "mask.bin", "offsets.npy"):  # identical chats: reuse train as val
        (sft_dir / f"val_{kind}").write_bytes((sft_dir / f"train_{kind}").read_bytes())
    model_cfg = {"vocab_size": tok.vocab_size, "block_size": 32, "n_layer": 2, "n_head": 2}
    base_cfg = config_from_dict({"model": {**model_cfg, "d_model": 32}})
    torch.manual_seed(0)
    meta = {"tokenizer": "bpe", "bpe": tok.to_dict(), "vocab_size": tok.vocab_size}
    checkpoint.save(
        tmp_path / "base.pt",
        {
            "model": GPT(base_cfg.model).state_dict(),
            "config": base_cfg.to_dict(),
            "tokenizer": meta,
        },
    )
    train = {
        "dataset": "sft",
        "out_dir": str(tmp_path / "out"),
        "batch_size": 8,
        "max_steps": 150,
        "lr": 3e-3,
        "min_lr": 3e-4,
        "warmup_steps": 10,
        "eval_interval": 50,
        "eval_steps": 2,
        "log_interval": 50,
        "device": "cpu",
        "dtype": "float32",
    }
    (tmp_path / "sft.yaml").write_text(json.dumps({"train": train}))
    out = torchrun(
        "-m", "babygpt.train.sft", "--config", "sft.yaml", "--init", "base.pt", cwd=tmp_path
    )
    assert "x 2 GPUs" in out
    best = checkpoint.load(tmp_path / "out" / "best.pt")
    assert best["val_loss"] < 0.3  # learned the chat with batches split over two processes
