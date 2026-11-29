from pathlib import Path

import pytest

from babygpt.config import Config, ConfigError, ModelConfig, config_from_dict, load_config

CONFIGS = sorted((Path(__file__).resolve().parent.parent / "configs").glob("*.yaml"))


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(text)
    return path


def test_configs_folder_is_not_empty():
    assert CONFIGS, "expected at least one YAML file in configs/"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads(path):
    cfg = load_config(path)
    assert isinstance(cfg, Config)
    assert cfg.model.d_model % cfg.model.n_head == 0


def test_config_rejects_bad_heads():
    with pytest.raises(ConfigError, match="divisible"):
        ModelConfig(d_model=30, n_head=4)


def test_config_rejects_unknown_key(tmp_path):
    path = write_yaml(tmp_path, "model:\n  n_layers: 6\n")  # typo: should be n_layer
    with pytest.raises(ConfigError, match="unknown keys in 'model'"):
        load_config(path)


def test_config_rejects_unknown_section():
    with pytest.raises(ConfigError, match="unknown top-level keys"):
        config_from_dict({"modle": {}})


def test_config_reads_scientific_notation(tmp_path):
    # PyYAML parses "1e-3" as a string; the loader must still turn it into a float.
    path = write_yaml(tmp_path, "train:\n  lr: 1e-3\n  min_lr: 1e-4\n")
    cfg = load_config(path)
    assert cfg.train.lr == pytest.approx(0.001)
    assert cfg.train.min_lr == pytest.approx(0.0001)


def test_config_rejects_bad_dtype():
    with pytest.raises(ConfigError, match="dtype"):
        config_from_dict({"train": {"dtype": "fp8"}})


def test_config_rejects_warmup_longer_than_training():
    with pytest.raises(ConfigError, match="warmup_steps"):
        config_from_dict({"train": {"max_steps": 100, "warmup_steps": 100}})


def test_config_rejects_min_lr_above_lr():
    with pytest.raises(ConfigError, match="min_lr"):
        config_from_dict({"train": {"lr": 1e-4, "min_lr": 1e-3}})


def test_config_rejects_non_integer_layers():
    with pytest.raises(ConfigError, match="n_layer"):
        ModelConfig(n_layer=2.5)


def test_error_names_the_file(tmp_path):
    path = write_yaml(tmp_path, "model:\n  n_head: 5\n")  # 384 is not divisible by 5
    with pytest.raises(ConfigError, match="run.yaml"):
        load_config(path)


def test_tokens_per_step_matches_124m_plan(configs_dir):
    cfg = load_config(configs_dir / "fineweb_124m.yaml")
    assert cfg.tokens_per_step == 16 * 32 * 1024 == 524_288


def test_tiny_config_head_dim(tiny_config):
    assert tiny_config.head_dim == 16
