"""Regression evaluation metrics."""

import numpy as np


def mean_squared_error(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Targets and predictions must have the same non-empty shape.")
    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Targets and predictions must have the same non-empty shape.")
    total = np.sum((y_true - np.mean(y_true)) ** 2)
    if total == 0:
        raise ValueError("R² is undefined when the target is constant.")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / total)
