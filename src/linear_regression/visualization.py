"""Matplotlib visualizations for training and fitted predictions."""

import matplotlib.pyplot as plt
import numpy as np

from .optimization import predict


def plot_training_history(history):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(history) + 1), history, linewidth=2)
    ax.set(title="Training convergence", xlabel="Epoch", ylabel="Half mean-squared error")
    ax.grid(alpha=0.25)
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
