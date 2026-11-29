import json

import numpy as np
import pytest
import torch

from babygpt.data.loader import get_batch, load_dataset


@pytest.fixture
def data():
    return np.arange(1000, dtype=np.uint16)


def test_batch_shapes_and_dtype(data):
    x, y = get_batch(data, batch_size=4, block_size=8)
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == torch.int64


def test_loader_targets_shifted(data):
    x, y = get_batch(data, batch_size=4, block_size=8)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)  # data is 0, 1, 2, ... so the next id is +1


def test_loader_reaches_last_token_safely():
    data = np.arange(9, dtype=np.uint16)  # exactly block_size + 1 tokens: one valid window
    x, y = get_batch(data, batch_size=3, block_size=8)
    assert torch.equal(x[0], torch.arange(8))
    assert torch.equal(y[0], torch.arange(1, 9))


def test_loader_rejects_too_little_data():
    with pytest.raises(ValueError):
        get_batch(np.arange(8, dtype=np.uint16), batch_size=1, block_size=8)


def test_generator_makes_batches_repeatable(data):
    a = get_batch(data, 4, 8, generator=torch.Generator().manual_seed(7))
    b = get_batch(data, 4, 8, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0])


def test_load_dataset_reads_files(tmp_path):
    np.arange(100, dtype=np.uint16).tofile(tmp_path / "train.bin")
    np.arange(20, dtype=np.uint16).tofile(tmp_path / "val.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 100}))
    train, val, meta = load_dataset(tmp_path)
    assert len(train) == 100 and len(val) == 20 and meta["vocab_size"] == 100


def test_load_dataset_explains_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare"):
        load_dataset(tmp_path)
