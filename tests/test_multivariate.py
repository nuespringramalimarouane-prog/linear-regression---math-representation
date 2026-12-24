import numpy as np
import pytest

from linear_regression.metrics import r2_score
from linear_regression.optimization import multivariate_gradient_descent, predict_multivariate


def test_multivariate_gradient_descent_learns_linear_relationship():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(500, 3))
    y = 2.5 * x[:, 0] - 1.2 * x[:, 1] + 0.7 * x[:, 2] + 0.4
    weights, bias, history = multivariate_gradient_descent(x, y, alpha=0.05, iterations=1200, l2=0)
    assert r2_score(y, predict_multivariate(x, weights, bias)) > 0.999
    assert history[-1] < history[0]
    assert np.all(np.diff(history) <= 1e-10)


def test_multivariate_optimizer_rejects_misaligned_shapes():
    with pytest.raises(ValueError):
        multivariate_gradient_descent(np.ones((4, 2)), np.ones(3))
