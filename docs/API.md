# API reference

Import the supported API from the linear_regression package.

## Data

- load_dataset(path=DEFAULT_DATASET): returns the original one-feature sqft_living and price arrays.
- load_house_dataset(path=DEFAULT_DATASET): returns a feature matrix, target vector, and feature-name tuple. ZIP code is one-hot encoded.
- split_data(x, y, train_fraction=0.8, shuffle=False, seed=42): returns aligned train/test partitions. Enable shuffle for randomized evaluation.
- standardize(train, test): single-feature scaling using training statistics.
- standardize_features(train, test): column-wise scaling using training statistics.

## Optimization

- compute_cost(x, y, weight, bias): one-feature half mean-squared error.
- compute_gradients(x, y, weight, bias): analytical scalar gradients.
- batch_gradient_descent(...): scalar full-batch updates.
- matrix_gradient_descent(...): scalar full-batch updates expressed with matrix operations.
- mini_batch_gradient_descent(...): reproducible scalar mini-batch updates.
- multivariate_gradient_descent(x, y, alpha=0.05, iterations=2000, l2=1e-5): multi-feature full-batch optimizer; returns weights, bias, and full-training cost history.
- predict_multivariate(x, weights, bias): multi-feature predictions.

The multivariate optimizer expects standardized features and target values. Its step size is capped using the spectral bound of the design matrix.

## Metrics and CLI

- mean_squared_error(y_true, y_pred)
- r2_score(y_true, y_pred)

Run python -m linear_regression --help for CLI options.
