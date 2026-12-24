"""Command-line experiment orchestration."""

import argparse

import numpy as np

from .data import (
    DEFAULT_DATASET,
    load_dataset,
    load_house_dataset,
    split_data,
    standardize,
    standardize_features,
)
from .metrics import mean_squared_error, r2_score
from .optimization import (
    batch_gradient_descent,
    multivariate_gradient_descent,
    predict_multivariate,
)
from .visualization import plot_prediction_diagnostics, plot_training_history


def main():
    parser = argparse.ArgumentParser(
        description="Train multi-feature linear regression on King County house sales."
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATASET), help="King County housing CSV path."
    )
    parser.add_argument("--epochs", type=int, default=2000, help="Full-batch gradient updates.")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-5, help="L2 regularization strength.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.learning_rate <= 0 or args.l2 < 0:
        parser.error("epochs and learning-rate must be positive; l2 cannot be negative.")

    x, y, feature_names = load_house_dataset(args.data)
    x_train, x_test, y_train, y_test = split_data(x, y, shuffle=True, seed=42)
    xtr, xte, _, _ = standardize_features(x_train, x_test)
    y_mean, y_scale = float(np.mean(y_train)), float(np.std(y_train))
    if y_scale == 0:
        raise ValueError("The training target must have non-zero variance.")
    ytr = (y_train - y_mean) / y_scale
    weights, bias, history = multivariate_gradient_descent(
        xtr, ytr, alpha=args.learning_rate, iterations=args.epochs, l2=args.l2
    )
    train_pred = predict_multivariate(xtr, weights, bias) * y_scale + y_mean
    test_pred = predict_multivariate(xte, weights, bias) * y_scale + y_mean

    # Compare against the original one-feature exercise on the exact same split.
    baseline_x, baseline_y = load_dataset(args.data)
    bx_train, bx_test, by_train, by_test = split_data(baseline_x, baseline_y, shuffle=True, seed=42)
    bx_train, bx_test, _, _ = standardize(bx_train, bx_test)
    by_mean, by_scale = float(np.mean(by_train)), float(np.std(by_train))
    base_weight, base_bias, _ = batch_gradient_descent(
        bx_train,
        (by_train - by_mean) / by_scale,
        alpha=args.learning_rate,
        iterations=args.epochs,
    )
    baseline_pred = (base_weight * bx_test + base_bias) * by_scale + by_mean

    print("\nMulti-feature linear regression\n--------------------------------")
    print(f"Training samples       : {len(y_train):,}")
    print(f"Test samples           : {len(y_test):,}")
    print(f"Input features         : {len(feature_names)} (including ZIP-code indicators)")
    print(f"Single-feature test R² : {r2_score(by_test, baseline_pred):.4f}")
    print(f"Multi-feature train R² : {r2_score(y_train, train_pred):.4f}")
    print(f"Multi-feature test R²  : {r2_score(y_test, test_pred):.4f}")
    print(f"Train RMSE             : {mean_squared_error(y_train, train_pred) ** 0.5:,.2f}")
    print(f"Test RMSE              : {mean_squared_error(y_test, test_pred) ** 0.5:,.2f}")
    print(f"Final cost             : {history[-1]:.6f}")
    if not args.no_plots:
        plot_training_history(history)
        plot_prediction_diagnostics(y_test, test_pred)


if __name__ == "__main__":
    main()
