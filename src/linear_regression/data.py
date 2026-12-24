"""Dataset loading, splitting, and feature standardization."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "kc_house_data.csv"


def load_dataset(path=DEFAULT_DATASET):
    frame = pd.read_csv(path)
    missing = {"sqft_living", "price"}.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    x, y = frame["sqft_living"].to_numpy(dtype=float), frame["price"].to_numpy(dtype=float)
    if x.size == 0 or x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset columns must contain matching, non-empty finite values.")
    return x, y


def split_data(x, y, train_fraction=0.8):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional arrays with equal lengths.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    split = int(x.size * train_fraction)
    if split == 0 or split == x.size:
        raise ValueError("The dataset is too small for the requested split.")
    return x[:split], x[split:], y[:split], y[split:]


def standardize(train, test):
    mean, scale = float(np.mean(train)), float(np.std(train))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Cannot standardize a constant or invalid feature.")
    return (train - mean) / scale, (test - mean) / scale, mean, scale
