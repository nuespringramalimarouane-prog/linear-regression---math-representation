"""Dataset loading, reproducible splitting, and leakage-safe feature scaling."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "kc_house_data.csv"
HOUSE_NUMERIC_FEATURES = (
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
)


def load_dataset(path=DEFAULT_DATASET):
    """Load the original one-feature exercise arrays (living area, price)."""
    frame = pd.read_csv(path)
    missing = {"sqft_living", "price"}.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    x = frame["sqft_living"].to_numpy(dtype=float)
    y = frame["price"].to_numpy(dtype=float)
    if x.size == 0 or x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset columns must contain matching, non-empty finite values.")
    return x, y


def load_house_dataset(path=DEFAULT_DATASET):
    """Load multivariate features and one-hot encode ZIP code; exclude ID and date."""
    frame = pd.read_csv(path)
    missing = set(HOUSE_NUMERIC_FEATURES + ("zipcode", "price")).difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    numeric = frame.loc[:, HOUSE_NUMERIC_FEATURES].astype(float)
    zipcode = pd.get_dummies(frame["zipcode"].astype(str), prefix="zipcode", dtype=float)
    features = pd.concat((numeric, zipcode), axis=1)
    x, y = features.to_numpy(dtype=float), frame["price"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset features and target must contain only finite values.")
    return x, y, tuple(features.columns)


def split_data(x, y, train_fraction=0.8, *, shuffle=False, seed=42):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim < 1 or y.ndim != 1 or x.shape[0] != y.size:
        raise ValueError("x and y must have matching first dimensions.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if shuffle:
        indices = np.random.default_rng(seed).permutation(y.size)
        x, y = x[indices], y[indices]
    split = int(y.size * train_fraction)
    if split == 0 or split == y.size:
        raise ValueError("The dataset is too small for the requested split.")
    return x[:split], x[split:], y[:split], y[split:]


def standardize(train, test):
    """Standardize a single feature using training statistics only."""
    mean, scale = float(np.mean(train)), float(np.std(train))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Cannot standardize a constant or invalid feature.")
    return (train - mean) / scale, (test - mean) / scale, mean, scale


def standardize_features(train, test):
    """Standardize columns using training statistics; tolerate constant columns."""
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return (train - mean) / scale, (test - mean) / scale, mean, scale
