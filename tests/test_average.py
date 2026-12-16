import json

import pytest
import torch

from babygpt.config import ConfigError, config_from_dict
from babygpt.train import average, checkpoint
from babygpt.train.pretrain import snapshot_due, train
from tests.test_training import toy_config, toy_dataset  # noqa: F401  (fixture)


def test_snapshot_schedule():
    tc = config_from_dict({"train": {"snapshot_every": 100, "snapshot_from": 1900}}).train
    assert [s for s in range(0, 2400, 50) if snapshot_due(tc, s)] == [1900, 2000, 2100, 2200, 2300]
    off = config_from_dict({}).train
    assert not any(snapshot_due(off, s) for s in range(0, 5000, 50))
    with pytest.raises(ConfigError):
        config_from_dict({"train": {"snapshot_every": -1}})


def test_average_is_the_mean_of_the_weights(tmp_path):
    a = {"model": {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor(3)}, "config": {}, "step": 1}
    b = {"model": {"w": torch.tensor([3.0, 6.0]), "n": torch.tensor(4)}, "config": {}, "step": 2}
    checkpoint.save(tmp_path / "a.pt", a)
    checkpoint.save(tmp_path / "b.pt", b)
    avg = average.average([tmp_path / "a.pt", tmp_path / "b.pt"])
    assert torch.equal(avg["model"]["w"], torch.tensor([2.0, 4.0]))
    assert avg["model"]["n"].item() == 4 and avg["step"] == 2  # ints: the last one's


def test_training_saves_snapshots_and_averaging_picks_final(toy_dataset):  # noqa: F811
    cfg = toy_config(toy_dataset, max_steps=40, eval_interval=10, snapshot_every=10,
                     snapshot_from=20)  # fmt: skip
    train(cfg, toy_dataset / "data", lambda _: None)
    run = toy_dataset / "out"
    assert sorted(p.name for p in run.glob("snap_*.pt")) == [
        "snap_000020.pt", "snap_000030.pt", "snap_000040.pt"]  # fmt: skip
    # The final step already has a snapshot, so latest.pt isn't added twice.
    assert [p.name for p in average.snapshots(run, last=5)][-1] == "snap_000040.pt"

    report = average.run(run, toy_dataset / "data", last=3, device="cpu")
    assert report["final"] in ("avg.pt", "best.pt")
    assert json.loads((run / "average.json").read_text()) == report
    final = checkpoint.load(run / "final.pt")
    assert final["config"]["model"]["d_model"] == 32 and "model" in final


def test_snapshots_add_the_final_weights_when_unsnapped(tmp_path):
    for step in (10, 20, 30):
        checkpoint.save(tmp_path / f"snap_{step:06d}.pt", {"step": step})
    checkpoint.save(tmp_path / "latest.pt", {"step": 35})
    names = [p.name for p in average.snapshots(tmp_path, last=3)]
    assert names == ["snap_000020.pt", "snap_000030.pt", "latest.pt"]
