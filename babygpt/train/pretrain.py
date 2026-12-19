"""Pretraining loop: teach the model to predict the next token.

Usage:
    python -m babygpt.train.pretrain --config configs/shakespeare_char.yaml
    python -m babygpt.train.pretrain --config configs/shakespeare_char.yaml --max-steps 200
    python -m babygpt.train.pretrain --config configs/fineweb_42m.yaml --resume
    torchrun --standalone --nproc_per_node 2 -m babygpt.train.pretrain --config ...  # 2 GPUs

Writes to the run's out_dir:
    latest.pt    full training state (model, optimizer, RNGs) for --resume
    best.pt      model weights with the lowest val loss so far (use this one for sampling)
    log.csv      train/val loss at every evaluation
    samples.txt  generated text at every evaluation
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from babygpt.config import Config, config_from_dict, load_config
from babygpt.data.loader import get_batch, load_dataset
from babygpt.inference.sampling import generate
from babygpt.model.gpt import GPT
from babygpt.tokenizer.load import start_ids, tokenizer_from_meta
from babygpt.train import checkpoint
from babygpt.train import distributed as ddp
from babygpt.train.optim import optimizer_for
from babygpt.train.schedule import lr_at, set_lr
from babygpt.utils import pick_dtype, set_seed

EVAL_SEED = 1234  # same validation batches at every eval, so losses are comparable


def make_autocast(device: torch.device, dtype: torch.dtype) -> Callable[[], Any]:
    def autocast() -> contextlib.AbstractContextManager:
        if dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype)

    return autocast


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: np.ndarray,
    batch_size: int,
    steps: int,
    device: torch.device,
    autocast: Callable[[], contextlib.AbstractContextManager],
) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(EVAL_SEED)
    total = 0.0
    for _ in range(steps):
        x, y = get_batch(data, batch_size, model.config.block_size, device, gen)
        with autocast():
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / steps


def train(
    cfg: Config,
    data_dir: Path = Path("data"),
    log: Callable[[str], Any] = print,
    resume: bool = False,
    stop_at: int | None = None,
    init: Path | None = None,
    hours: float | None = None,
) -> dict:
    """Run pretraining. ``resume`` continues from out_dir/latest.pt if it exists.

    ``init`` starts from another checkpoint's weights (fresh optimizer and schedule), for
    continued pretraining on new data. ``stop_at`` ends the run early at that step (after
    its checkpoint), which simulates a disconnect in tests and lets you split a long run
    across sessions. ``hours`` stops cleanly once that much time has passed (a Kaggle
    session ends after 12 hours): the step in progress finishes, latest.pt is saved, and
    the next session continues with ``resume``. A finished run writes out_dir/done.json.
    """
    deadline = time.time() + hours * 3600 if hours else None
    tc, mc = cfg.train, cfg.model
    set_seed(tc.seed)
    dist = ddp.setup(tc.device)
    device = dist.device
    if not dist.main:
        log = lambda *_: None  # noqa: E731  only the main process logs
    batch_size, accum = ddp.split_batch(tc.batch_size, tc.grad_accum_steps, dist.world)
    dtype = pick_dtype(tc.dtype, device)
    autocast = make_autocast(device, dtype)

    train_data, val_data, meta = load_dataset(data_dir / tc.dataset)
    if meta["vocab_size"] > mc.vocab_size:
        raise ValueError(
            f"dataset has {meta['vocab_size']} tokens but model.vocab_size is {mc.vocab_size}"
        )
    tokenizer = tokenizer_from_meta(meta) if meta.get("tokenizer") in ("char", "bpe") else None

    model = GPT(mc).to(device)
    optimizer = optimizer_for(model, tc, device)
    # float16 needs loss scaling so small gradients don't round to zero; bf16 doesn't.
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    # Each process draws different batches: same seed plus its rank.
    batch_gen = torch.Generator().manual_seed(tc.seed + dist.rank)
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest, best = out_dir / "latest.pt", out_dir / "best.pt"

    start_step, best_val = 0, math.inf
    if init is not None and not (resume and latest.exists()):
        model.load_state_dict(checkpoint.load(init, device)["model"])
        log(f"initialised weights from {init}")
    if resume and latest.exists():
        state = checkpoint.load(latest, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        gens = state.get("batch_gen_all") or [state["batch_gen"]]
        if len(gens) == dist.world:
            batch_gen.set_state(gens[dist.rank].cpu())  # map_location may have put it on the GPU
        checkpoint.set_rng_state(state["rng"])
        start_step, best_val = state["step"], state["best_val"]
        log(f"resumed from {latest} at step {start_step} (best val {best_val:.4f})")

    step_model = ddp.wrap(dist, model)
    step_model = torch.compile(step_model) if tc.compile else step_model
    gpus = f" x {dist.world} GPUs" if dist.enabled else ""
    log(
        f"BabyGPT {model.num_params() / 1e6:.2f}M params | device {device}{gpus} | {dtype} | "
        f"{cfg.tokens_per_step:,} tokens/step | {tc.max_steps} steps"
    )
    log_path = out_dir / "log.csv"
    fresh_log = start_step == 0 or not log_path.exists()
    log_file = log_path.open("w" if fresh_log else "a", newline="") if dist.main else None
    writer = csv.writer(log_file) if log_file else None
    if fresh_log and writer:
        writer.writerow(["step", "train_loss", "val_loss", "lr"])

    def evaluate(step: int, lr: float) -> tuple[float, float]:
        nonlocal best_val
        gens = ddp.gather(dist, batch_gen.get_state())  # every process must join this call
        if not dist.main:
            ddp.barrier(dist)  # wait while the main process evaluates and saves
            return math.nan, math.nan
        tr = estimate_loss(model, train_data, tc.batch_size, tc.eval_steps, device, autocast)
        va = estimate_loss(model, val_data, tc.batch_size, tc.eval_steps, device, autocast)
        writer.writerow([step, f"{tr:.4f}", f"{va:.4f}", f"{lr:.6g}"])
        log_file.flush()
        is_best = va < best_val
        log(f"step {step:>6} | train {tr:.4f} | val {va:.4f}" + (" | new best" if is_best else ""))
        if tokenizer is not None:
            # Seeded so samples are comparable, and done before saving RNG state below.
            torch.manual_seed(step)
            start = torch.tensor([start_ids(tokenizer, "")], device=device)
            out = generate(model, start, 300, temperature=0.8, top_k=50)[0].tolist()
            with (out_dir / "samples.txt").open("a") as f:
                f.write(
                    f"===== step {step} | val {va:.4f} =====\n{tokenizer.decode(out).strip()}\n\n"
                )
        weights = {
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "step": step,
            "val_loss": va,
            "tokenizer": meta,
        }
        if is_best:
            # best.pt keeps the lowest-val-loss weights: if training starts to overfit,
            # latest.pt gets worse but best.pt doesn't.
            best_val = va
            checkpoint.save(best, weights)
        if snapshot_due(tc, step):
            # Weights only, for averaging the last checkpoints (babygpt.train.average).
            checkpoint.save(out_dir / f"snap_{step:06d}.pt", weights)
        checkpoint.save(
            latest,
            {
                **weights,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "batch_gen": gens[0],
                "batch_gen_all": gens,
                "rng": checkpoint.rng_state(),
                "best_val": best_val,
            },
        )
        ddp.barrier(dist)
        return tr, va

    t0 = time.time()
    train_loss = val_loss = math.nan
    for step in range(start_step, tc.max_steps):
        lr = lr_at(tc, step)
        set_lr(optimizer, lr, tc.lr)
        if step % tc.eval_interval == 0 and not (resume and step == start_step and step > 0):
            train_loss, val_loss = evaluate(step, lr)
        if stop_at is not None and step >= stop_at:
            log(f"stopping at step {step} as requested; resume with --resume")
            if log_file:
                log_file.close()
            ddp.cleanup(dist)
            return {"stopped_at": step, "checkpoint": latest, "best_val_loss": best_val}

        # Gradient accumulation: several small batches add up to one big batch.
        for micro in range(accum):
            x, y = get_batch(train_data, batch_size, mc.block_size, device, batch_gen)
            with ddp.maybe_no_sync(step_model, sync=micro == accum - 1), autocast():
                _, loss = step_model(x, y)
                scaler.scale(loss / accum).backward()
        if tc.grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % tc.log_interval == 0:
            # .item() waits for the GPU, so only call it on logging steps.
            dt = time.time() - t0
            t0 = time.time()
            steps_done = tc.log_interval if step > start_step else 1
            tok_s = cfg.tokens_per_step * steps_done / max(dt, 1e-9)
            norm = f" | grad norm {grad_norm.item():.2f}" if tc.grad_clip > 0 else ""
            mem = ""
            if device.type == "cuda":
                mem = f" | {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB"
            log(
                f"step {step:>6} | loss {loss.item():.4f} | lr {lr:.2e}{norm} | "
                f"{tok_s:,.0f} tok/s{mem}"
            )

        if deadline is not None and step + 1 < tc.max_steps and _past(deadline, dist, device):
            nxt = step + 1
            evaluate(nxt, lr_at(tc, nxt))  # saves latest.pt for the next session
            log(f"time limit: stopped after step {step}, saved {latest}; continue with --resume")
            if log_file:
                log_file.close()
            ddp.cleanup(dist)
            return {"stopped_at": nxt, "checkpoint": latest, "best_val_loss": best_val}

    final_lr = lr_at(tc, tc.max_steps)
    train_loss, val_loss = evaluate(tc.max_steps, final_lr)
    if log_file:
        log_file.close()
        (out_dir / "done.json").write_text(
            f'{{"step": {tc.max_steps}, "val_loss": {val_loss:.4f}, "best_val": {best_val:.4f}}}\n'
        )
    ddp.cleanup(dist)
    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val,
        "checkpoint": latest,
        "best_checkpoint": best,
        "params": model.num_params(),
    }


def snapshot_due(tc: Any, step: int) -> bool:
    """Should this evaluation also save a weight snapshot for checkpoint averaging?"""
    every = tc.snapshot_every
    return bool(every) and step > 0 and step >= tc.snapshot_from and step % every == 0


def _past(deadline: float, dist: ddp.Dist, device: torch.device) -> bool:
    """Has the deadline passed? Every GPU must agree, or one would wait forever for another."""
    late = time.time() > deadline
    if not dist.enabled:
        return late
    flag = torch.tensor([float(late)], device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


def config_with_overrides(path: str, **overrides: Any) -> Config:
    cfg = load_config(path)
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if "max_steps" in overrides:  # keep short dry runs (the 3-step preflight) valid
        steps = overrides["max_steps"]
        if cfg.train.warmup_steps >= steps:
            overrides["warmup_steps"] = steps // 10
        if cfg.train.decay_steps > steps:  # the anneal decays over 2,200 steps
            overrides["decay_steps"] = steps - overrides.get("warmup_steps", cfg.train.warmup_steps)
    return config_from_dict(
        {
            "model": dataclasses.asdict(cfg.model),
            "train": {**dataclasses.asdict(cfg.train), **overrides},
        }
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain BabyGPT.")
    parser.add_argument("--config", required=True, help="YAML file in configs/")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--out-dir", dest="out_dir")
    parser.add_argument("--resume", action="store_true", help="continue from out_dir/latest.pt")
    parser.add_argument(
        "--init", help="start from this checkpoint's weights (continued pretraining)"
    )
    parser.add_argument(
        "--hours", type=float, help="save and stop after this many hours (resume later)"
    )
    args = parser.parse_args(argv)

    cfg = config_with_overrides(
        args.config, max_steps=args.max_steps, device=args.device, out_dir=args.out_dir
    )
    result = train(cfg, Path(args.data_dir), resume=args.resume, init=args.init, hours=args.hours)
    if os.environ.get("RANK", "0") == "0" and "stopped_at" in result:
        print(f"paused at step {result['stopped_at']} | run again with --resume to continue")
    elif os.environ.get("RANK", "0") == "0":  # one summary line, not one per GPU
        print(f"done | best val loss {result['best_val_loss']:.4f} | best weights {out_best(cfg)}")


def out_best(cfg: Config) -> Path:
    return Path(cfg.train.out_dir) / "best.pt"


if __name__ == "__main__":
    main()
