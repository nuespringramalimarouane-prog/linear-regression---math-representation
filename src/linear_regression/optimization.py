"""Gradient-descent optimizers and shared mathematical primitives."""

import numpy as np


def predict(x, weight, bias):
    return weight * np.asarray(x, dtype=float) + bias


def compute_cost(x, y, weight, bias):
    errors = predict(x, weight, bias) - np.asarray(y, dtype=float)
    if errors.size == 0:
        raise ValueError("Cannot compute cost for an empty dataset.")
    return float(np.mean(errors**2) / 2)


def compute_gradients(x, y, weight, bias):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("x and y must be non-empty one-dimensional arrays of equal length.")
    errors = predict(x, weight, bias) - y
    return float(np.mean(errors * x)), float(np.mean(errors))


def _validate(x, y, alpha, iterations):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("x and y must be non-empty one-dimensional arrays of equal length.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training data must contain only finite values.")
    if not np.isfinite(alpha) or alpha <= 0 or iterations <= 0:
        raise ValueError("Learning rate and iteration count must be positive.")
    return x, y


def batch_gradient_descent(x, y, weight=0.0, bias=0.0, alpha=0.01, iterations=1000):
    x, y = _validate(x, y, alpha, iterations)
    history = []
    for _ in range(iterations):
        dw, db = compute_gradients(x, y, weight, bias)
        weight, bias = weight - alpha * dw, bias - alpha * db
        history.append(compute_cost(x, y, weight, bias))
    return float(weight), float(bias), history


def mini_batch_gradient_descent(
    x, y, weight=0.0, bias=0.0, alpha=0.15, epochs=100, batch_size=32, seed=42
):
    x, y = _validate(x, y, alpha, epochs)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    rng, history = np.random.default_rng(seed), []
    for _ in range(epochs):
        indices = rng.permutation(x.size)
        for start in range(0, x.size, batch_size):
            batch = indices[start : start + batch_size]
            dw, db = compute_gradients(x[batch], y[batch], weight, bias)
            weight, bias = weight - alpha * dw, bias - alpha * db
        history.append(compute_cost(x, y, weight, bias))
    return float(weight), float(bias), history


def matrix_gradient_descent(x, y, weight=0.0, bias=0.0, alpha=0.15, iterations=1000):
    """Batch gradient descent expressed as a two-parameter matrix operation."""
    x, y = _validate(x, y, alpha, iterations)
    design = np.column_stack((x, np.ones_like(x)))
    theta = np.array([weight, bias], dtype=float)
    history = []
    for _ in range(iterations):
        errors = design @ theta - y
        gradient = (design.T @ errors) / y.size
        theta -= alpha * gradient
        history.append(compute_cost(x, y, theta[0], theta[1]))
    return float(theta[0]), float(theta[1]), history
