"""DPO (Direct Preference Optimization): learn from better-vs-worse reply pairs.

    python -m babygpt.train.dpo --config configs/v1.4.0/dpo.yaml --init out/v1.4.0/sft/best.pt
    torchrun --standalone --nproc_per_node 2 -m babygpt.train.dpo ...   # 2 GPUs

For each pair the policy model should make the chosen reply more likely, and the rejected
one less likely, than a frozen copy of itself (the reference) does:

    loss = -log sigmoid(beta * [(log p(chosen) - log ref(chosen))
                              - (log p(rejected) - log ref(rejected))])

Only the reply tokens count (the prompt is masked). The reference keeps the model from
drifting too far from what fine-tuning taught it. Writes best.pt (lowest val loss).
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from babygpt.config import config_from_dict, load_config
from babygpt.model.gpt import GPT
from babygpt.tokenizer.bpe import BPETokenizer
from babygpt.train import checkpoint
from babygpt.train import distributed as ddp
from babygpt.train.optim import make_optimizer
from babygpt.train.pretrain import make_autocast
from babygpt.train.schedule import get_lr
from babygpt.utils import pick_dtype, set_seed


def collate(rows: list[tuple], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack chosen then rejected sequences: (2B, T) inputs and (2B, T) next-token masks."""
    seqs = [(r[0], r[1]) for r in rows] + [(r[2], r[3]) for r in rows]
    width = max(len(ids) for ids, _ in seqs)
    x = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    m = torch.zeros((len(seqs), width), dtype=torch.float32)
    for i, (ids, mask) in enumerate(seqs):
        x[i, : len(ids)] = torch.tensor(ids)
        m[i, : len(mask)] = torch.tensor(mask, dtype=torch.float32)
    return x.to(device), m.to(device)


def sequence_logprobs(model, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token) over the reply tokens of each sequence."""
    logits, _ = model(x[:, :-1])
    logp = F.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask[:, 1:]).sum(-1)


def dpo_loss(
    policy, ref, x, mask, beta: float, sft_weight: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (loss, accuracy): how often the chosen reply wins under the implicit reward.

    ``sft_weight`` > 0 adds the chosen replies' per-token log-loss (RPO-style), so the model
    keeps learning the good answers directly and can't drift by just pushing bad ones down.
    """
    b = x.size(0) // 2
    pol = sequence_logprobs(policy, x, mask)
    with torch.no_grad():
        refl = sequence_logprobs(ref, x, mask)
    margin = beta * ((pol[:b] - refl[:b]) - (pol[b:] - refl[b:]))
    loss = -F.logsigmoid(margin).mean()
    if sft_weight > 0:
        n_tokens = mask[:b, 1:].sum(-1).clamp(min=1)
        loss = loss + sft_weight * (-(pol[:b] / n_tokens).mean())
    return loss, (margin > 0).float().mean()


def train_dpo(
    train_cfg, init: Path, data_dir: Path = Path("data"), log: Callable[[str], Any] = print
) -> dict:
    tc = train_cfg.train
    set_seed(tc.seed)
    dist = ddp.setup(tc.device)
    device = dist.device
    if not dist.main:
        log = lambda *_: None  # noqa: E731  only the main process logs
    batch_size, accum = ddp.split_batch(tc.batch_size, tc.grad_accum_steps, dist.world)
    dtype = pick_dtype(tc.dtype, device)
    autocast = make_autocast(device, dtype)
    beta = float(tc.beta)

    base = checkpoint.load(init, device)
    cfg = config_from_dict({**base["config"], "train": dataclasses.asdict(tc)})
    policy = GPT(cfg.model).to(device)
    policy.load_state_dict(base["model"])
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = BPETokenizer.from_dict(base["tokenizer"]["bpe"])
    data = torch.load(Path(data_dir) / tc.dataset / "pairs.pt", weights_only=False)
    if data["fingerprint"] != tok.fingerprint():
        raise ValueError("preference pairs were tokenized with a different tokenizer")
    train_rows, val_rows = data["train"], data["val"]
    pad = tok.special_tokens["<|end|>"]

    optimizer = make_optimizer(policy, tc.lr, tc.weight_decay, device)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    step_model = ddp.wrap(dist, policy)
    gen = torch.Generator().manual_seed(tc.seed + dist.rank)
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"DPO from {init} | {len(train_rows):,} train / {len(val_rows):,} val pairs | "
        f"beta {beta} | {device}" + (f" x {dist.world} GPUs" if dist.enabled else "")
    )
    log_file = (out_dir / "log.csv").open("w", newline="") if dist.main else None
    writer = csv.writer(log_file) if log_file else None
    if writer:
        writer.writerow(["step", "val_loss", "val_accuracy", "lr"])
    best_val = math.inf

    @torch.no_grad()
    def evaluate(step: int, lr: float) -> None:
        nonlocal best_val
        if not dist.main:
            ddp.barrier(dist)
            return
        policy.eval()
        losses, accs = [], []
        for i in range(0, min(len(val_rows), tc.eval_steps * batch_size), batch_size):
            x, m = collate(val_rows[i : i + batch_size], pad, device)
            with autocast():
                loss, acc = dpo_loss(policy, ref, x, m, beta, tc.sft_weight)
            losses.append(loss.item())
            accs.append(acc.item())
        policy.train()
        va, vacc = sum(losses) / len(losses), sum(accs) / len(accs)
        writer.writerow([step, f"{va:.4f}", f"{vacc:.4f}", f"{lr:.6g}"])
        log_file.flush()
        is_best = va < best_val
        log(
            f"step {step:>5} | val loss {va:.4f} | val acc {vacc:.0%}"
            + (" | new best" if is_best else "")
        )
        if is_best:
            best_val = va
            checkpoint.save(
                out_dir / "best.pt",
                {"model": policy.state_dict(), "config": cfg.to_dict(), "step": step,
                 "val_loss": va, "tokenizer": base["tokenizer"], "sft": True, "dpo": True},
            )  # fmt: skip
        ddp.barrier(dist)

    t0 = time.time()
    for step in range(tc.max_steps):
        lr = get_lr(step, tc.lr, tc.min_lr, tc.warmup_steps, tc.max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        if step % tc.eval_interval == 0:
            evaluate(step, lr)
        for micro in range(accum):
            picks = torch.randint(len(train_rows), (batch_size,), generator=gen).tolist()
            x, m = collate([train_rows[i] for i in picks], pad, device)
            with ddp.maybe_no_sync(step_model, sync=micro == accum - 1), autocast():
                loss, acc = dpo_loss(step_model, ref, x, m, beta, tc.sft_weight)
                scaler.scale(loss / accum).backward()
        if tc.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), tc.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if step % tc.log_interval == 0:
            log(f"step {step:>5} | loss {loss.item():.4f} | acc {acc.item():.0%} | "
                f"lr {lr:.2e} | {time.time() - t0:.0f}s")  # fmt: skip
    evaluate(tc.max_steps, tc.min_lr)
    if log_file:
        log_file.close()
    ddp.cleanup(dist)
    return {"best_val_loss": best_val, "best_checkpoint": out_dir / "best.pt"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="DPO-tune BabyGPT on preference pairs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--init", required=True, help="fine-tuned chat model to start from")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", dest="out_dir")
    parser.add_argument("--max-steps", dest="max_steps", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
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
        overrides["warmup_steps"] = args.max_steps // 10
    if overrides:
        cfg = config_from_dict(
            {
                "model": dataclasses.asdict(cfg.model),
                "train": {**dataclasses.asdict(cfg.train), **overrides},
            }
        )
    result = train_dpo(cfg, Path(args.init), Path(args.data_dir))
    if os.environ.get("RANK", "0") == "0":
        print(
            f"done | best DPO val loss {result['best_val_loss']:.4f} | {result['best_checkpoint']}"
        )


if __name__ == "__main__":
    main()
