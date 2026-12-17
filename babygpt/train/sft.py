"""Chat fine-tuning (SFT): turn a pretrained base model into an assistant.

Usage:
    python -m babygpt.train.sft --config configs/sft_42m.yaml --init out/42m/best.pt
    torchrun --standalone --nproc_per_node 2 -m babygpt.train.sft --config ... --init ...  # 2 GPUs

Starts from the base model's weights and trains on conversations, with the loss only on
the assistant's tokens. Writes best.pt (lowest chat val loss), log.csv and samples.txt.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from babygpt.chat import reply
from babygpt.config import Config, config_from_dict, load_config
from babygpt.data.identity import SYSTEM_PROMPT
from babygpt.data.prepare_sft import load_chat_data
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.train import checkpoint
from babygpt.train import distributed as ddp
from babygpt.train.optim import optimizer_for
from babygpt.train.pretrain import _past, make_autocast
from babygpt.train.schedule import lr_at, set_lr
from babygpt.utils import pick_dtype, set_seed

SAMPLE_PROMPTS = [
    "Hi! Who are you?",
    "What is the capital of France?",
    "Give me three tips for studying better.",
    "Explain what a neural network is in simple words.",
]


@torch.no_grad()
def chat_val_loss(model, data, batch_size, steps, device, autocast) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(steps):
        x, y = data.batch(batch_size, model.config.block_size, device, gen)
        with autocast():
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / steps


def finetune(
    train_cfg: Config,
    init: Path,
    data_dir: Path = Path("data"),
    log: Callable[[str], Any] = print,
    hours: float | None = None,
) -> dict:
    """Fine-tune ``init`` on chats. ``hours`` stops training early once that much time has
    passed (the last step finishes, then a final evaluation saves best.pt as usual), so a
    Kaggle session always ends with a saved model instead of being cut off."""
    deadline = time.time() + hours * 3600 if hours else None
    tc = train_cfg.train
    set_seed(tc.seed)
    dist = ddp.setup(tc.device)
    device = dist.device
    if not dist.main:
        log = lambda *_: None  # noqa: E731  only the main process logs
    batch_size, accum = ddp.split_batch(tc.batch_size, tc.grad_accum_steps, dist.world)
    dtype = pick_dtype(tc.dtype, device)
    autocast = make_autocast(device, dtype)

    base = checkpoint.load(init, device)
    cfg = config_from_dict({**base["config"], "train": dataclasses.asdict(tc)})
    model = GPT(cfg.model).to(device)
    model.load_state_dict(base["model"])
    tok_meta = base["tokenizer"]
    tok = BPETokenizer.from_dict(tok_meta["bpe"])

    train_data, val_data, meta = load_chat_data(data_dir / tc.dataset)
    if meta["fingerprint"] != tok.fingerprint():
        raise ValueError("chat data was tokenized with a different tokenizer than the base model")

    optimizer = optimizer_for(model, tc, device)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    gen = torch.Generator().manual_seed(tc.seed + dist.rank)  # different batches per GPU
    step_model = ddp.wrap(dist, model)
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"SFT from {init} | {len(train_data):,} train / {len(val_data):,} val conversations | "
        f"{model.num_params() / 1e6:.2f}M params | {device}"
        + (f" x {dist.world} GPUs" if dist.enabled else "")
        + f" | {dtype}"
    )
    log_file = (out_dir / "log.csv").open("w", newline="") if dist.main else None
    writer = csv.writer(log_file) if log_file else None
    if writer:
        writer.writerow(["step", "val_loss", "lr"])
    best_val = math.inf

    def evaluate(step: int, lr: float) -> float:
        nonlocal best_val
        if not dist.main:
            ddp.barrier(dist)  # wait while the main process evaluates and saves
            return math.nan
        va = chat_val_loss(model, val_data, tc.batch_size, tc.eval_steps, device, autocast)
        writer.writerow([step, f"{va:.4f}", f"{lr:.6g}"])
        log_file.flush()
        torch.manual_seed(step)
        with (out_dir / "samples.txt").open("a") as f:
            f.write(f"===== step {step} | chat val {va:.4f} =====\n")
            for p in SAMPLE_PROMPTS:
                answer, _ = reply(
                    model,
                    tok,
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                    120,
                )
                f.write(f"user: {p}\nbabygpt: {answer}\n\n")
        is_best = va < best_val
        log(f"step {step:>5} | chat val {va:.4f}" + (" | new best" if is_best else ""))
        if is_best:
            best_val = va
            checkpoint.save(
                out_dir / "best.pt",
                {
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "step": step,
                    "val_loss": va,
                    "tokenizer": tok_meta,
                    "sft": True,
                },
            )
        ddp.barrier(dist)
        return va

    t0 = time.time()
    end = tc.max_steps
    for step in range(tc.max_steps):
        lr = lr_at(tc, step)
        set_lr(optimizer, lr, tc.lr)
        if step % tc.eval_interval == 0:
            evaluate(step, lr)
        for micro in range(accum):
            x, y = train_data.batch(batch_size, cfg.model.block_size, device, gen)
            with ddp.maybe_no_sync(step_model, sync=micro == accum - 1), autocast():
                _, loss = step_model(x, y)
                scaler.scale(loss / accum).backward()
        if tc.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if step % tc.log_interval == 0:
            log(f"step {step:>5} | loss {loss.item():.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
        if deadline is not None and step + 1 < tc.max_steps and _past(deadline, dist, device):
            end = step + 1
            log(f"time limit: stopped after {end} of {tc.max_steps} steps")
            break

    final = evaluate(end, lr_at(tc, end))
    if log_file:
        log_file.close()
    ddp.cleanup(dist)
    result = {"val_loss": final, "best_val_loss": best_val, "best_checkpoint": out_dir / "best.pt"}
    return result if end == tc.max_steps else {**result, "stopped_at": end}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat fine-tune BabyGPT.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--init", required=True, help="base model checkpoint (best.pt)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", dest="out_dir")
    parser.add_argument("--max-steps", dest="max_steps", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--hours", type=float, help="stop training after this many hours")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    overrides = {
        k: v
        for k, v in {
            "out_dir": args.out_dir,
            "max_steps": args.max_steps,
            "device": args.device,
        }.items()
        if v
    }
    if args.max_steps and cfg.train.warmup_steps >= args.max_steps:
        overrides["warmup_steps"] = args.max_steps // 10  # keep short dry runs valid
    if overrides:
        cfg = config_from_dict(
            {
                "model": dataclasses.asdict(cfg.model),
                "train": {**dataclasses.asdict(cfg.train), **overrides},
            }
        )
    result = finetune(cfg, Path(args.init), Path(args.data_dir), hours=args.hours)
    if os.environ.get("RANK", "0") == "0":  # one summary line, not one per GPU
        print(f"done | best chat val {result['best_val_loss']:.4f} | {result['best_checkpoint']}")


if __name__ == "__main__":
    main()
