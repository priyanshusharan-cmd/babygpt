"""Run configuration: model shape and training settings, loaded from YAML.

Every training run is described by one YAML file in ``configs/`` with two sections,
``model`` and ``train``. Unknown keys are rejected so a typo like ``n_layers`` fails
loudly instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DTYPES = ("auto", "float32", "bfloat16", "float16")
DEVICES = ("auto", "cpu", "cuda", "mps")


class ConfigError(ValueError):
    """Raised when a config file or value is invalid."""


@dataclass
class ModelConfig:
    vocab_size: int = 65
    block_size: int = 256  # context length in tokens
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0
    bias: bool = True  # biases in Linear and LayerNorm layers, as in GPT-2
    fused_attention: bool = True  # PyTorch's fused kernel; False uses the hand-written math
    # v2 architecture switches. The defaults are v1's GPT-2 design, so v1 checkpoints load.
    n_kv_head: int = 0  # key/value heads for grouped-query attention; 0 = one per query head
    pos_emb: str = "learned"  # "learned" position embeddings or "rope" (rotary)
    rope_theta: float = 10000.0
    norm: str = "layernorm"  # or "rmsnorm"
    mlp: str = "gelu"  # or "swiglu"
    ffn_hidden: int = 0  # MLP hidden size; 0 = 4 x d_model (gelu) or ~8/3 x d_model (swiglu)
    qk_norm: bool = False  # RMSNorm on queries and keys: bounded attention logits

    def __post_init__(self) -> None:
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "d_model"):
            _require_positive_int(name, getattr(self, name))
        if self.d_model % self.n_head != 0:
            raise ConfigError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        for name in ("n_kv_head", "ffn_hidden"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"{name} must be an integer >= 0, got {value!r}")
        if self.n_head % self.kv_heads != 0:
            raise ConfigError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.kv_heads})"
            )
        for name, choices in (
            ("pos_emb", ("learned", "rope")),
            ("norm", ("layernorm", "rmsnorm")),
            ("mlp", ("gelu", "swiglu")),
        ):
            if getattr(self, name) not in choices:
                raise ConfigError(f"{name} must be one of {choices}, got {getattr(self, name)!r}")
        if self.pos_emb == "rope" and self.head_dim % 2:
            raise ConfigError(f"RoPE needs an even head size, got {self.head_dim}")
        if self.rope_theta <= 0:
            raise ConfigError(f"rope_theta must be positive, got {self.rope_theta}")
        _require_bool("qk_norm", self.qk_norm)
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(f"dropout must be in [0, 1), got {self.dropout}")
        _require_bool("bias", self.bias)
        _require_bool("fused_attention", self.fused_attention)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def kv_heads(self) -> int:
        return self.n_kv_head or self.n_head

    @property
    def mlp_hidden(self) -> int:
        if self.ffn_hidden:
            return self.ffn_hidden
        if self.mlp == "gelu":
            return 4 * self.d_model
        return -(-8 * self.d_model // 3 // 64) * 64  # ~8/3 d, rounded up to a multiple of 64


@dataclass
class TrainConfig:
    dataset: str = "shakespeare_char"
    out_dir: str = "out/run"
    batch_size: int = 64  # sequences per micro-batch
    grad_accum_steps: int = 1  # micro-batches per optimizer step
    max_steps: int = 5000
    lr: float = 1e-3  # peak learning rate
    min_lr: float = 1e-4  # learning rate at the end of cosine decay
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0  # 0 disables clipping
    eval_interval: int = 250
    eval_steps: int = 200  # batches averaged per evaluation
    log_interval: int = 10
    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    beta: float = 0.1  # DPO only: how strongly preferences pull away from the reference
    sft_weight: float = 0.0  # DPO only: weight of the chosen replies' log-loss (RPO)
    optimizer: str = "adamw"  # or "muon": Muon for block matrices, AdamW (lr) for the rest
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.0
    schedule: str = "cosine"  # or "wsd": warmup, stable, then decay over decay_steps
    decay_steps: int = 0
    # Weight snapshots for checkpoint averaging: from step snapshot_from on, every
    # snapshot_every steps also save snap_<step>.pt (weights only). 0 = off.
    snapshot_every: int = 0
    snapshot_from: int = 0

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "grad_accum_steps",
            "max_steps",
            "eval_interval",
            "eval_steps",
            "log_interval",
        ):
            _require_positive_int(name, getattr(self, name))
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise ConfigError(f"warmup_steps must be an integer, got {self.warmup_steps!r}")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ConfigError(
                f"warmup_steps ({self.warmup_steps}) must be >= 0 and less than "
                f"max_steps ({self.max_steps})"
            )
        if not 0 < self.min_lr <= self.lr:
            raise ConfigError(f"need 0 < min_lr <= lr, got min_lr={self.min_lr}, lr={self.lr}")
        if self.weight_decay < 0 or self.grad_clip < 0:
            raise ConfigError("weight_decay and grad_clip must be >= 0")
        if self.dtype not in DTYPES:
            raise ConfigError(f"dtype must be one of {DTYPES}, got {self.dtype!r}")
        if self.device not in DEVICES:
            raise ConfigError(f"device must be one of {DEVICES}, got {self.device!r}")
        _require_bool("compile", self.compile)
        if self.optimizer not in ("adamw", "muon"):
            raise ConfigError(f"optimizer must be 'adamw' or 'muon', got {self.optimizer!r}")
        if self.schedule not in ("cosine", "wsd"):
            raise ConfigError(f"schedule must be 'cosine' or 'wsd', got {self.schedule!r}")
        if isinstance(self.decay_steps, bool) or not isinstance(self.decay_steps, int):
            raise ConfigError(f"decay_steps must be an integer, got {self.decay_steps!r}")
        if not 0 <= self.decay_steps <= self.max_steps:
            raise ConfigError(f"need 0 <= decay_steps <= max_steps, got {self.decay_steps}")
        for name in ("snapshot_every", "snapshot_from"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"{name} must be an integer >= 0, got {value!r}")
        if self.muon_lr <= 0 or not 0 <= self.muon_momentum < 1 or self.muon_weight_decay < 0:
            raise ConfigError("need muon_lr > 0, 0 <= muon_momentum < 1, muon_weight_decay >= 0")


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def tokens_per_step(self) -> int:
        """Tokens processed per optimizer step, across all micro-batches."""
        return self.train.batch_size * self.train.grad_accum_steps * self.model.block_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """Read a YAML config file and return a validated Config."""
    path = Path(path)
    with path.open() as f:
        raw = yaml.safe_load(f) or {}
    try:
        return config_from_dict(raw)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def config_from_dict(raw: Any) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping with 'model' and 'train' sections")
    unknown = set(raw) - {"model", "train"}
    if unknown:
        raise ConfigError(f"unknown top-level keys: {sorted(unknown)}")
    return Config(
        model=_build(ModelConfig, raw.get("model") or {}, "model"),
        train=_build(TrainConfig, raw.get("train") or {}, "train"),
    )


def _build(cls: type, values: Any, section: str) -> Any:
    if not isinstance(values, dict):
        raise ConfigError(f"'{section}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(
            f"unknown keys in '{section}': {sorted(unknown)} (allowed: {sorted(allowed)})"
        )
    values = dict(values)
    for f in fields(cls):
        # YAML reads "1e-3" as a string (it needs "1.0e-3" to be a float), so coerce.
        if f.name in values and isinstance(f.default, float):
            values[f.name] = _as_float(f.name, values[f.name])
    return cls(**values)


def _as_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise ConfigError(f"{name} must be a number, got {value!r}")


def _require_positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer, got {value!r}")


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false, got {value!r}")
