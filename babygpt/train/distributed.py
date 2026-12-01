"""Train on several GPUs at once with DDP (Distributed Data Parallel).

Launch with torchrun, one process per GPU:
    torchrun --standalone --nproc_per_node 2 -m babygpt.train.pretrain --config ...

Each process holds a full copy of the model and trains on its own share of every batch.
After each backward pass DDP averages the gradients across GPUs, so all copies take the
same optimizer step. The run behaves like a single-GPU run with the same total batch,
only faster. Without torchrun (no WORLD_SIZE set) everything here is a no-op.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from babygpt.utils import pick_device


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = torch.device("cpu")

    @property
    def enabled(self) -> bool:
        return self.world > 1

    @property
    def main(self) -> bool:
        """Only the main process logs, evaluates and writes files."""
        return self.rank == 0


def setup(device_preference: str = "auto") -> Dist:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return Dist(device=pick_device(device_preference))
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if device_preference in ("auto", "cuda") and torch.cuda.is_available():
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"
    else:  # CPU processes, used by the tests
        device, backend = torch.device("cpu"), "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend)
    return Dist(rank, world, local, device)


def cleanup(d: Dist) -> None:
    if d.enabled and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def barrier(d: Dist) -> None:
    if d.enabled:
        dist.barrier()


def gather(d: Dist, obj: Any) -> list[Any]:
    """Collect one picklable object from every process (in rank order)."""
    if not d.enabled:
        return [obj]
    out: list[Any] = [None] * d.world
    dist.all_gather_object(out, obj)
    return out


def split_batch(batch_size: int, grad_accum: int, world: int) -> tuple[int, int]:
    """Share one optimizer step's work across any number of GPUs.

    The total batch (batch_size x grad_accum) stays the same when it divides evenly:
    fewer accumulation steps per GPU first (keeps each GPU's micro-batch big), otherwise a
    smaller micro-batch. When nothing divides (e.g. 3 GPUs), the closest split is used,
    never smaller than the original total, so any GPU count works.
    """
    if grad_accum % world == 0:
        return batch_size, grad_accum // world
    if batch_size % world == 0:
        return batch_size // world, grad_accum
    total = batch_size * grad_accum
    per_gpu = -(-total // world)  # ceil
    accum = max(1, -(-per_gpu // batch_size))
    return -(-per_gpu // accum), accum


def wrap(d: Dist, model: torch.nn.Module) -> torch.nn.Module:
    if not d.enabled:
        return model
    from torch.nn.parallel import DistributedDataParallel

    ids = [d.local_rank] if d.device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=ids)


def maybe_no_sync(model: torch.nn.Module, sync: bool) -> contextlib.AbstractContextManager:
    """Skip the gradient all-reduce on accumulation micro-steps; sync only on the last one."""
    if sync or not hasattr(model, "no_sync"):
        return contextlib.nullcontext()
    return model.no_sync()
