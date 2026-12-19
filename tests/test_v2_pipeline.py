"""The v2 pipeline: configs, notebooks, and train.sh across two "Kaggle sessions"."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from babygpt.config import load_config
from babygpt.data.shards import ShardWriter, write_meta
from babygpt.model.gpt import GPT
from tests.conftest import REPO_ROOT

V2 = REPO_ROOT / "configs" / "v2.0"


@pytest.mark.parametrize("name", ["pretrain", "anneal"])
def test_v2_stage_configs(name):
    cfg = load_config(V2 / f"{name}.yaml")
    assert GPT(cfg.model).num_params() == 125_081_664
    assert cfg.tokens_per_step == 524_288  # same batch in tokens for both stages
    assert cfg.train.optimizer == "muon" and cfg.train.schedule == "wsd"
    assert cfg.train.compile  # uncompiled, the 125M model runs out of T4 memory


def test_main_stage_holds_the_peak_and_anneal_decays():
    main, anneal = load_config(V2 / "pretrain.yaml"), load_config(V2 / "anneal.yaml")
    assert main.train.decay_steps == 0  # stable.pt is a pre-decay checkpoint
    assert anneal.train.decay_steps == anneal.train.max_steps - anneal.train.warmup_steps
    assert main.tokens_per_step * main.train.max_steps / 1e9 == pytest.approx(7.18, abs=0.01)
    assert anneal.model.block_size == 2 * main.model.block_size


def test_ablation_runs_differ_only_where_intended():
    runs = {n: load_config(V2 / f"ablate_{n}.yaml") for n in ("v1", "v2_adamw", "v2_muon")}
    assert {r.tokens_per_step * r.train.max_steps for r in runs.values()} == {150_732_800}
    assert runs["v2_adamw"].model == runs["v2_muon"].model
    assert runs["v1"].model.pos_emb == "learned" and runs["v2_muon"].train.optimizer == "muon"


def test_notebooks_are_up_to_date(tmp_path):
    """The committed notebooks are exactly what make_notebooks.py writes."""
    before = {p.name: p.read_text() for p in (REPO_ROOT / "notebooks").glob("babygpt-v2-*")}
    subprocess.run([sys.executable, "scripts/v2/make_notebooks.py"], cwd=REPO_ROOT, check=True,
                   capture_output=True)  # fmt: skip
    after = {p.name: p.read_text() for p in (REPO_ROOT / "notebooks").glob("babygpt-v2-*")}
    assert before == after and len(after) == 8


def test_sft_batches_pad_only_to_the_longest_chat(tmp_path):
    from babygpt.data.prepare_sft import ChatData

    lengths = [5, 9, 3]
    ids = (np.arange(sum(lengths)) % 50).astype(np.uint16)
    ids.tofile(tmp_path / "train_tokens.bin")
    np.ones(len(ids), dtype=np.uint8).tofile(tmp_path / "train_mask.bin")
    np.save(tmp_path / "train_offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
    data = ChatData(tmp_path, "train", pad_id=0)
    x, y = data.batch(16, block_size=2048, generator=torch.Generator().manual_seed(0))
    assert x.shape[1] == 8  # longest chat (9 tokens) minus one, not 2048
    assert x.shape == y.shape


def make_part(part, seed=0):
    """A tiny prepared data part (64-token vocab), laid out like a data notebook's output."""
    rng = np.random.default_rng(seed)
    shards = {}
    for split, n in (("train", 5000), ("val", 1000)):
        w = ShardWriter(part, split, shard_size=4000)
        w.add(rng.integers(0, 64, n))
        shards[split] = w.close()
    write_meta(part, {"tokenizer": "none", "vocab_size": 64, "fingerprint": "t",
                      "documents": 1, "total_tokens": 6000, "shards": shards})  # fmt: skip


def tiny_config(root, stage, block_size=16, **train):
    """The real stage config, shrunk: same settings, tiny model, CPU."""
    cfg = load_config(V2 / f"{stage}.yaml").to_dict()
    tiny = {
        "model": {**cfg["model"], "vocab_size": 64, "block_size": block_size, "n_layer": 2,
                  "n_head": 4, "n_kv_head": 2, "d_model": 32},
        "train": {**cfg["train"], "batch_size": 4, "grad_accum_steps": 1, "eval_steps": 2,
                  "log_interval": 5, "device": "cpu", "dtype": "float32", "compile": False,
                  **train},
    }  # fmt: skip
    path = root / f"tiny_{stage}.json"
    path.write_text(json.dumps(tiny))  # JSON is valid YAML
    return path


def make_inputs(root):
    """A tiny main-stage data part as a Kaggle input, and the tiny main-stage config."""
    make_part(root / "inputs" / "babygpt-v2-01-data-part-1" / "v2_main_part1")
    tiny_config(root, "pretrain", max_steps=30, warmup_steps=2, eval_interval=10,
                snapshot_every=10, snapshot_from=20)  # fmt: skip
    return root / "inputs"


def run_train(root, inputs, work, hours, stage="main", config="tiny_pretrain.json"):
    path = f"{os.path.dirname(sys.executable)}{os.pathsep}{os.environ.get('PATH', '')}"
    # DATA: never the real run's /tmp data folder (Kaggle runs these tests before training).
    env = {**os.environ, "PATH": path, "INPUTS": str(inputs), "WORK": str(work), "DEVICE": "cpu",
           "HOURS": str(hours), "TRAIN_CONFIG": str(root / config),
           "DATA": str(root / "data")}  # fmt: skip
    return subprocess.run(["bash", "scripts/v2/train.sh", stage], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True)  # fmt: skip


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_train_script_continues_across_sessions(tmp_path):
    inputs = make_inputs(tmp_path)
    first = run_train(tmp_path, inputs, tmp_path / "work1", hours=1e-7)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "session over" in first.stdout and "PREFLIGHT" in first.stdout
    out1 = tmp_path / "work1" / "babygpt-v2" / "pretrain"
    assert (out1 / "latest.pt").exists() and not (out1 / "done.json").exists()

    # Next session: the first session's output is now one of the inputs.
    shutil.copytree(tmp_path / "work1", inputs / "babygpt-v2-06-pretrain")
    second = run_train(tmp_path, inputs, tmp_path / "work2", hours=1.0)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "continuing from the previous session" in second.stdout
    assert "FINISHED" in second.stdout
    out2 = tmp_path / "work2" / "babygpt-v2" / "pretrain"
    assert json.loads((out2 / "done.json").read_text())["step"] == 30
    steps = [int(r.split(",")[0]) for r in (out2 / "log.csv").read_text().split()[1:]]
    assert steps[0] == 0 and steps[-1] == 30  # one log across both sessions
    # The last snapshots (steps 20 and 30) are averaged into final.pt.
    assert "averaging the last checkpoints" in second.stdout
    report = json.loads((out2 / "average.json").read_text())
    assert report["averaged"] == ["snap_000020.pt", "snap_000030.pt"]
    assert (out2 / "final.pt").exists()
    assert "benchmarks need a BPE-tokenized model: skipped" in second.stdout

    third = run_train(tmp_path, inputs, tmp_path / "work2", hours=1.0)
    assert "already finished" in third.stdout

    # The anneal: the finished main stage plus an older, unfinished copy of it as inputs
    # (the newest must win), the anneal data, and the real anneal settings (its 3-step
    # preflight once failed: decay_steps 2,200 > max_steps 3).
    ann = tmp_path / "anneal_inputs"
    shutil.copytree(tmp_path / "work1", ann / "babygpt-v2-06-pretrain-old")
    shutil.copytree(tmp_path / "work2", ann / "babygpt-v2-06-pretrain")
    make_part(ann / "babygpt-v2-04-data-anneal" / "v2_anneal", seed=1)
    tiny_config(tmp_path, "anneal", block_size=32, batch_size=2, max_steps=20, warmup_steps=2,
                decay_steps=18, eval_interval=5, snapshot_every=5, snapshot_from=10)  # fmt: skip
    anneal = run_train(tmp_path, ann, tmp_path / "work3", hours=1.0, stage="anneal",
                       config="tiny_anneal.json")  # fmt: skip
    assert anneal.returncode == 0, anneal.stdout + anneal.stderr
    assert "PREFLIGHT" in anneal.stdout and "anneal FINISHED" in anneal.stdout
    assert "babygpt-v2-06-pretrain/babygpt-v2/pretrain/latest.pt" in anneal.stdout  # not -old
    out3 = tmp_path / "work3" / "babygpt-v2" / "anneal"
    assert json.loads((out3 / "done.json").read_text())["step"] == 20
    report = json.loads((out3 / "average.json").read_text())
    assert report["averaged"] == ["snap_000010.pt", "snap_000015.pt", "snap_000020.pt"]
    assert (out3 / "final.pt").exists()


def test_preflight_overrides_keep_every_stage_valid():
    """The 3-step preflight must work with each stage's real schedule."""
    from babygpt.train.pretrain import config_with_overrides

    for stage in ("pretrain", "anneal"):
        cfg = config_with_overrides(str(V2 / f"{stage}.yaml"), max_steps=3)
        assert cfg.train.max_steps == 3
        assert 0 <= cfg.train.warmup_steps < 3 and 0 <= cfg.train.decay_steps <= 3
    main = config_with_overrides(str(V2 / "pretrain.yaml"))  # no override: untouched
    assert main.train.max_steps == 13_700 and main.train.decay_steps == 0


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_find_newest_picks_the_run_that_got_furthest(tmp_path):
    for name, last in (("v16", 8593), ("v18", 9860), ("v14", 6656)):
        run = tmp_path / name / "babygpt-v2" / "pretrain"
        run.mkdir(parents=True)
        (run / "latest.pt").write_text("x")
        (run / "log.csv").write_text(f"step,train_loss,val_loss,lr\n0,9,9,0.1\n{last},3,3,0.1\n")
    script = "source scripts/v2/common.sh; find_newest babygpt-v2/pretrain/latest.pt"
    path = f"{os.path.dirname(sys.executable)}{os.pathsep}{os.environ.get('PATH', '')}"
    env = {**os.environ, "PATH": path, "INPUTS": str(tmp_path), "WORK": str(tmp_path / "work")}
    out = subprocess.run(["bash", "-c", script], cwd=REPO_ROOT, env=env, capture_output=True,
                         text=True, check=True).stdout.splitlines()[-1]  # fmt: skip
    assert out == str(tmp_path / "v18" / "babygpt-v2" / "pretrain" / "latest.pt")


def test_sft_micro_batch_fits_a_t4():
    """At most one 2,048-token chat per GPU per micro-batch, 32 chats per step."""
    from babygpt.train.distributed import split_batch

    tc = load_config(V2 / "sft.yaml").train
    batch, accum = split_batch(tc.batch_size, tc.grad_accum_steps, 2)
    assert batch * 2048 <= 2048 and batch * accum * 2 == 32
    assert tc.batch_size * tc.eval_steps >= 300  # enough chats for a steady val loss
