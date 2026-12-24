"""Educational NumPy implementation of linear regression and gradient descent."""

from .metrics import mean_squared_error, r2_score
from .model import LinearRegressionGD
from .optimization import (
    batch_gradient_descent,
    matrix_gradient_descent,
    mini_batch_gradient_descent,
    multivariate_gradient_descent,
    predict_multivariate,
)

__all__ = [
    "LinearRegressionGD",
    "batch_gradient_descent",
    "matrix_gradient_descent",
    "mean_squared_error",
    "mini_batch_gradient_descent",
    "multivariate_gradient_descent",
    "predict_multivariate",
    "r2_score",
]
