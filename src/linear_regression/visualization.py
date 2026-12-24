"""Clear, reproducible Matplotlib visualizations for model training and evaluation."""

import matplotlib.pyplot as plt
import numpy as np

from .optimization import predict


def plot_training_history(history):
    """Plot the deterministic full-batch objective as a smooth convergence curve."""
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("history must be a non-empty finite one-dimensional sequence.")
    epochs = np.arange(1, values.size + 1)
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=120)
    ax.plot(epochs, values, color="#6554C0", linewidth=2.4, label="Training cost")
    ax.scatter(
        [epochs[0], epochs[-1]],
        [values[0], values[-1]],
        color=["#E2A84A", "#2E8B70"],
        s=48,
        zorder=3,
    )
    ax.annotate(
        f"Start: {values[0]:.4f}",
        (epochs[0], values[0]),
        xytext=(10, 12),
        textcoords="offset points",
        fontsize=9,
    )
    ax.annotate(
        f"Final: {values[-1]:.4f}",
        (epochs[-1], values[-1]),
        xytext=(-8, 12),
        textcoords="offset points",
        ha="right",
        fontsize=9,
    )
    ax.set_title("Gradient descent convergence", fontsize=15, weight="bold", pad=14)
    ax.set_xlabel("Full-batch update", labelpad=8)
    ax.set_ylabel("Regularized half mean-squared error", labelpad=8)
    ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.28)
    ax.set_xlim(left=1)
    ax.margins(x=0.02, y=0.16)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    plt.show()


def plot_regression(x_train, y_train, x_mean, x_scale, weight, bias):
    line_x = np.linspace(float(np.min(x_train)), float(np.max(x_train)), 200)
    line_y = predict((line_x - x_mean) / x_scale, weight, bias)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(x_train, y_train, s=12, alpha=0.35, label="Training observations")
    ax.plot(line_x, line_y, linewidth=2.5, label="Fitted regression line")
    ax.set(title="House price vs. living area", xlabel="Living area (sq ft)", ylabel="Price")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_prediction_diagnostics(y_true, y_pred, seed=42):
    """Show held-out actual-vs-predicted fit and residual distribution."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Actual and predicted values must be aligned non-empty vectors.")
    rng = np.random.default_rng(seed)
    sample = rng.choice(y_true.size, min(y_true.size, 4000), replace=False)
    low = min(float(y_true.min()), float(y_pred.min()))
    high = max(float(y_true.max()), float(y_pred.max()))
    residuals = y_true - y_pred
    fig, (fit_ax, residual_ax) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=120)
    fit_ax.scatter(
        y_true[sample], y_pred[sample], s=13, alpha=0.35, color="#6554C0", edgecolors="none"
    )
    fit_ax.plot(
        [low, high], [low, high], "--", color="#D97757", linewidth=2, label="Ideal prediction"
    )
    fit_ax.set(
        title="Predicted vs. actual (test set)", xlabel="Actual price", ylabel="Predicted price"
    )
    fit_ax.legend(frameon=False)
    fit_ax.grid(alpha=0.25, linestyle="--")
    residual_ax.hist(residuals, bins=45, color="#8C83C7", alpha=0.85, edgecolor="white")
    residual_ax.axvline(0, color="#D97757", linestyle="--", linewidth=2)
    residual_ax.set(
        title="Test residual distribution",
        xlabel="Actual − predicted price",
        ylabel="Number of houses",
    )
    residual_ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    plt.show()
