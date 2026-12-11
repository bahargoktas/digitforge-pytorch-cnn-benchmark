import numpy as np
import pytest
import torch
from digitforge.data import load_split
from digitforge.models import make_model
from digitforge.engine import train_one


def test_data_shape_range_and_labels():
    d = load_split(42)
    assert d.images.shape == (1797, 8, 8)
    assert d.labels.shape == (1797,)
    assert d.images.min() >= 0 and d.images.max() <= 1
    assert set(np.unique(d.labels)) == set(range(10))


def test_splits_disjoint_and_cover_data():
    d = load_split(42)
    sets = [set(x.tolist()) for x in (d.train_idx, d.val_idx, d.test_idx)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(set.union(*sets)) == len(d.labels)


def test_splits_reproducible():
    first, second = load_split(42), load_split(42)
    assert all(np.array_equal(getattr(first, x), getattr(second, x))
               for x in ("train_idx", "val_idx", "test_idx"))


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_model_logits_shape(name):
    model = make_model(name)
    assert model(torch.zeros((4, 1, 8, 8))).shape == (4, 10)


def test_invalid_config_rejected(tmp_path):
    with pytest.raises(ValueError):
        train_one("mlp", epochs=0, batch_size=64, lr=1e-3, seed=42, output=tmp_path)


def test_one_epoch_end_to_end(tmp_path):
    result = train_one("mlp", epochs=1, batch_size=128, lr=1e-3, seed=42, output=tmp_path)
    assert 0 <= result.test_accuracy <= 1
    assert len(result.confusion) == 10
    assert (tmp_path / "mlp.pt").is_file()
