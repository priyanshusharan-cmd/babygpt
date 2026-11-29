"""Shared test fixtures.

Every model test uses a tiny shape so the whole suite runs on a laptop CPU in seconds.
"""

from pathlib import Path

import pytest
import torch

from babygpt.config import ModelConfig
from babygpt.model.gpt import GPT

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def tiny_config() -> ModelConfig:
    return ModelConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0)


@pytest.fixture
def tiny_model(tiny_config) -> GPT:
    """Tiny GPT in eval mode with a fixed seed, so results are repeatable."""
    torch.manual_seed(0)
    return GPT(tiny_config).eval()


@pytest.fixture
def configs_dir() -> Path:
    return REPO_ROOT / "configs"
