import random

import numpy as np
import pytest
import torch

from babygpt.utils import pick_device, pick_dtype, set_seed


def draw():
    return random.random(), np.random.rand(3), torch.randn(5)


def test_seed_is_deterministic():
    set_seed(0)
    py_a, np_a, torch_a = draw()
    set_seed(0)
    py_b, np_b, torch_b = draw()
    assert py_a == py_b
    assert np.array_equal(np_a, np_b)
    assert torch.equal(torch_a, torch_b)


def test_different_seeds_differ():
    set_seed(0)
    a = torch.randn(5)
    set_seed(1)
    b = torch.randn(5)
    assert not torch.equal(a, b)


def test_pick_device_cpu():
    assert pick_device("cpu") == torch.device("cpu")


def test_pick_device_auto_returns_known_type():
    assert pick_device("auto").type in {"cuda", "mps", "cpu"}


@pytest.mark.skipif(torch.cuda.is_available(), reason="machine has a CUDA GPU")
def test_pick_device_missing_cuda_raises():
    with pytest.raises(RuntimeError, match="cuda"):
        pick_device("cuda")


def test_pick_dtype_cpu_auto_is_float32():
    assert pick_dtype("auto", torch.device("cpu")) == torch.float32


@pytest.mark.parametrize(
    "capability, expected",
    [((7, 5), torch.float16), ((8, 0), torch.bfloat16), ((9, 0), torch.bfloat16)],
    ids=["T4", "A100", "H100"],
)
def test_pick_dtype_cuda_by_gpu_generation(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert pick_dtype("auto", torch.device("cuda")) == expected


def test_pick_dtype_explicit():
    cpu = torch.device("cpu")
    assert pick_dtype("bfloat16", cpu) == torch.bfloat16
    assert pick_dtype("float16", cpu) == torch.float16


def test_pick_dtype_rejects_unknown():
    with pytest.raises(ValueError):
        pick_dtype("fp8", torch.device("cpu"))
