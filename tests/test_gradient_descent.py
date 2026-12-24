import numpy as np

from gradient_descent import batch_gradient_descent, dj_wb_cal, gradient_descent
from linear_regression.metrics import mean_squared_error, r2_score
from linear_regression.optimization import batch_gradient_descent as vectorized
from linear_regression.optimization import (
    compute_cost,
    compute_gradients,
    mini_batch_gradient_descent,
)


def test_gradient_calculation():
    x, y = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])
    dw, db = dj_wb_cal(x, y, 0.0, 0.0)
    assert np.isclose(dw, -28 / 3) and np.isclose(db, -4.0)


def test_loop_gradient_descent_reduces_error():
    x = np.array([1.0, 2.0, 3.0])
    y = 2 * x
    w, b = gradient_descent(x, y, alpha=0.05, num_iters=500)
    assert np.mean((w * x + b - y) ** 2) < 0.01


def test_vectorized_gradient_matches_loop():
    x = np.array([1.0, 2.0, 3.0])
    y = 2 * x
    assert np.allclose(compute_gradients(x, y, 0.0, 0.0), dj_wb_cal(x, y, 0.0, 0.0))


def test_batch_training_converges():
    x = np.linspace(-2, 2, 80)
    y = 3.5 * x - 1.2
    w, b, history = vectorized(x, y, alpha=0.1, iterations=300)
    assert np.isclose(w, 3.5, atol=1e-3) and np.isclose(b, -1.2, atol=1e-3)
    assert history[-1] < history[0]


def test_minibatch_training_is_reproducible():
    x = np.linspace(-2, 2, 100)
    y = 4 * x + 2
    a = mini_batch_gradient_descent(x, y, epochs=80, seed=7)
    b = mini_batch_gradient_descent(x, y, epochs=80, seed=7)
    assert np.allclose(a[:2], b[:2]) and a[2] == b[2]


def test_metrics():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.0, 2.0, 2.0])
    assert np.isclose(mean_squared_error(y, pred), 1 / 3)
    assert np.isclose(r2_score(y, pred), 0.5)


def test_half_mse_cost():
    assert compute_cost(np.array([1.0]), np.array([3.0]), 1.0, 0.0) == 2.0


def test_legacy_alias():
    x = np.array([1.0, 2.0, 3.0])
    y = 2 * x
    assert np.allclose(gradient_descent(x, y), batch_gradient_descent(x, y))


def test_matrix_optimizer_matches_vectorized_batch():
    from linear_regression.optimization import matrix_gradient_descent

    x = np.linspace(-3, 3, 50)
    y = 2.75 * x + 4.0
    vector_result = vectorized(x, y, alpha=0.1, iterations=200)
    matrix_result = matrix_gradient_descent(x, y, alpha=0.1, iterations=200)
    assert np.allclose(vector_result[:2], matrix_result[:2])
    assert np.allclose(vector_result[2], matrix_result[2])
