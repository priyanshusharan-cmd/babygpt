"""Checkpoint averaging: average the last weight snapshots of a run into one model.

Usage:
    python -m babygpt.train.average --run out/v2.0/anneal --data-dir /tmp/babygpt-v2-data

Averaging the weights saved over the last stretch of the learning-rate decay usually
gives a model slightly better than any single one of them (Llama 3, SmolLM3, "LAWA").
The run must have saved snapshots (train.snapshot_every in its config). This writes:
    avg.pt        the averaged weights
    final.pt      whichever of avg.pt and best.pt has the lower val loss
    average.json  the val loss of each candidate and which one won
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from babygpt.config import config_from_dict
from babygpt.data.loader import load_dataset
from babygpt.model.gpt import GPT
from babygpt.train import checkpoint
from babygpt.train.pretrain import estimate_loss, make_autocast
from babygpt.utils import pick_device, pick_dtype


def snapshots(run: Path, last: int) -> list[Path]:
    """The run's last ``last`` snapshots, plus its final weights if they aren't one."""
    snaps = sorted(run.glob("snap_*.pt"))[-last:]
    latest = run / "latest.pt"
    if latest.exists() and snaps:
        step = checkpoint.load(latest)["step"]
        if not any(p.name == f"snap_{step:06d}.pt" for p in snaps):
            snaps = [*snaps[1:], latest] if len(snaps) >= last else [*snaps, latest]
    return snaps


def average(paths: list[Path]) -> dict:
    """Mean of the checkpoints' weights, in float32; keeps the last one's other fields."""
    if not paths:
        raise ValueError("no checkpoints to average")
    total: dict[str, torch.Tensor] = {}
    for path in paths:
        state = checkpoint.load(path)
        for k, v in state["model"].items():
            if not torch.is_floating_point(v):
                total[k] = v  # integer buffers can't be averaged: keep the last
            elif k in total:
                total[k] += v.float()
            else:
                total[k] = v.float().clone()
    n = len(paths)
    model = {k: (v / n if torch.is_floating_point(v) else v) for k, v in total.items()}
    last = state
    return {
        "model": model,
        "config": last["config"],
        "step": last["step"],
        "tokenizer": last.get("tokenizer"),
        "averaged": [p.name for p in paths],
    }


def val_loss(weights: dict, data_dir: Path, device: torch.device) -> float:
    cfg = config_from_dict(weights["config"])
    model = GPT(cfg.model).to(device)
    model.load_state_dict(weights["model"])
    _, val, _ = load_dataset(data_dir / cfg.train.dataset)
    autocast = make_autocast(device, pick_dtype(cfg.train.dtype, device))
    tc = cfg.train
    return estimate_loss(model, val, tc.batch_size, tc.eval_steps, device, autocast)


def run(run_dir: Path, data_dir: Path, last: int = 5, device: str = "auto") -> dict:
    run_dir = Path(run_dir)
    dev = pick_device(device)
    paths = snapshots(run_dir, last)
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 snapshots in {run_dir}, found {len(paths)}")
    avg = average(paths)
    avg["val_loss"] = val_loss(avg, data_dir, dev)
    checkpoint.save(run_dir / "avg.pt", avg)
    best = run_dir / "best.pt"
    best_val = val_loss(checkpoint.load(best), data_dir, dev) if best.exists() else float("inf")
    winner = "avg.pt" if avg["val_loss"] <= best_val else "best.pt"
    shutil.copyfile(run_dir / winner, run_dir / "final.pt")
    report = {
        "averaged": avg["averaged"],
        "avg_val_loss": round(avg["val_loss"], 4),
        "best_val_loss": round(best_val, 4),
        "final": winner,
    }
    (run_dir / "average.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Average a run's last weight snapshots.")
    parser.add_argument("--run", required=True, help="the run's out_dir")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--last", type=int, default=5, help="how many snapshots to average")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    report = run(Path(args.run), Path(args.data_dir), args.last, args.device)
    print(
        f"averaged {len(report['averaged'])} checkpoints: val {report['avg_val_loss']:.4f} "
        f"vs best.pt {report['best_val_loss']:.4f} -> final.pt = {report['final']}"
    )


if __name__ == "__main__":
    main()
