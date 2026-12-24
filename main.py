"""Backward-compatible entry point and helper exports for the original script."""

from linear_regression.cli import main
from linear_regression.data import load_dataset, split_data
from linear_regression.data import standardize as normalize_features
from linear_regression.metrics import r2_score as r2_score_np
from linear_regression.optimization import (
    batch_gradient_descent,
    compute_cost,
    compute_gradients,
    predict,
)

__all__ = [
    "batch_gradient_descent",
    "compute_cost",
    "compute_gradients",
    "load_dataset",
    "main",
    "normalize_features",
    "predict",
    "r2_score_np",
    "split_data",
]

if __name__ == "__main__":
    main()
