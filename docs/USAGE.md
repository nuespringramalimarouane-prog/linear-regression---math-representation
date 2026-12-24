# Usage guide

## Standard run

After installing the project in editable mode, execute:

    python -m linear_regression

The command loads the full King County housing dataset, creates a reproducible shuffled 80/20 train/test split, standardizes 17 numerical features and one-hot encoded ZIP-code indicators using training-only statistics, and fits a multi-feature model with full-batch gradient descent.

The CLI reports a one-feature baseline and the multi-feature model's train/test R² and RMSE. It opens a smooth cost-convergence plot and held-out prediction diagnostics.

## Options

    python -m linear_regression --epochs 2500 --learning-rate 0.05
    python -m linear_regression --data path/to/another.csv --no-plots

The CSV must contain the King County columns used by the feature pipeline, including price, ZIP code, and the documented numeric house attributes. The original scalar API still accepts a dataset containing only sqft_living and price.

## Importing the one-feature educational API

    import numpy as np
    from linear_regression.optimization import mini_batch_gradient_descent

    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    weight, bias, history = mini_batch_gradient_descent(x, y, epochs=200)

See the API reference for function contracts and the mathematics guide for derivations.
