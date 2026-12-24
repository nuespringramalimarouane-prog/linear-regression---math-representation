"""Compatibility API for the matrix-form exercise."""

from linear_regression.optimization import matrix_gradient_descent


def matrices_gradient_descent(x, y, w_init=0.0, b_init=0.0, alpha=0.15, num_iters=1000):
    return matrix_gradient_descent(x, y, w_init, b_init, alpha, num_iters)
