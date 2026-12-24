"""A minimal one-feature linear model."""

import numpy as np


class LinearRegressionGD:
    """Linear model y_hat = weight * x + bias."""

    def __init__(self, weight=0.0, bias=0.0):
        self.weight, self.bias = float(weight), float(bias)

    def predict(self, x):
        return self.weight * np.asarray(x, dtype=float) + self.bias
