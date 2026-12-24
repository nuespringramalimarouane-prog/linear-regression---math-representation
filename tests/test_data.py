import numpy as np
import pytest

from linear_regression.data import load_dataset, split_data, standardize


def test_bundled_dataset_loads_from_project_data_directory():
    x, y = load_dataset()
    assert x.shape == y.shape
    assert x.size > 20_000
    assert np.isfinite(x).all() and np.isfinite(y).all()


def test_split_preserves_alignment():
    x = np.arange(10)
    y = x * 10
    xt, xv, yt, yv = split_data(x, y)
    assert len(xt) == 8
    assert np.array_equal(xv, [8, 9])
    assert np.array_equal(yt, xt * 10)
    assert np.array_equal(yv, [80, 90])


def test_standardize_uses_training_statistics():
    train, test, mean, scale = standardize(np.array([1.0, 2.0, 3.0]), np.array([4.0]))
    assert np.isclose(train.mean(), 0.0)
    assert np.isclose(train.std(), 1.0)
    assert np.isclose(test[0], (4 - mean) / scale)


def test_constant_feature_rejected():
    with pytest.raises(ValueError):
        standardize(np.array([2.0, 2.0]), np.array([2.0]))


def test_invalid_split_rejected():
    with pytest.raises(ValueError):
        split_data(np.arange(5), np.arange(5), train_fraction=1.0)
