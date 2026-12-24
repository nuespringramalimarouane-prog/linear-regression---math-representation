import numpy as np
import pytest

from linear_regression.data import (
    load_dataset,
    load_house_dataset,
    split_data,
    standardize,
    standardize_features,
)


def test_bundled_dataset_loads_from_project_data_directory():
    x, y = load_dataset()
    assert x.shape == y.shape
    assert x.size > 20_000
    assert np.isfinite(x).all() and np.isfinite(y).all()


def test_full_house_dataset_exposes_numeric_and_zipcode_features():
    x, y, names = load_house_dataset()
    assert x.shape[0] == y.size > 20_000
    assert x.shape[1] == len(names) > 50
    assert "sqft_living" in names
    assert any(name.startswith("zipcode_") for name in names)
    assert np.isfinite(x).all() and np.isfinite(y).all()


def test_split_preserves_alignment():
    x = np.arange(10)
    y = x * 10
    xt, xv, yt, yv = split_data(x, y)
    assert len(xt) == 8
    assert np.array_equal(xv, [8, 9])
    assert np.array_equal(yt, xt * 10)
    assert np.array_equal(yv, [80, 90])


def test_shuffled_split_is_reproducible_and_aligned():
    x = np.arange(100).reshape(50, 2)
    y = np.arange(50)
    first, second = split_data(x, y, shuffle=True), split_data(x, y, shuffle=True)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)
    assert not np.array_equal(first[0], x[:40])


def test_standardize_uses_training_statistics():
    train, test, mean, scale = standardize(np.array([1.0, 2.0, 3.0]), np.array([4.0]))
    assert np.isclose(train.mean(), 0.0)
    assert np.isclose(train.std(), 1.0)
    assert np.isclose(test[0], (4 - mean) / scale)


def test_matrix_standardization_handles_constant_columns():
    train = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    scaled, test, mean, scale = standardize_features(train, np.array([[4.0, 5.0]]))
    assert np.allclose(scaled.mean(axis=0), 0)
    assert np.allclose(test, [[np.sqrt(6), 0.0]])
    assert scale[1] == 1.0


def test_constant_feature_rejected():
    with pytest.raises(ValueError):
        standardize(np.array([2.0, 2.0]), np.array([2.0]))


def test_invalid_split_rejected():
    with pytest.raises(ValueError):
        split_data(np.arange(5), np.arange(5), train_fraction=1.0)
