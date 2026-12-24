# API reference

Import the supported API from `linear_regression` after installing the project.

## Optimization

- `compute_cost(x, y, weight, bias) -> float`: half mean-squared error.
- `compute_gradients(x, y, weight, bias) -> (dJ/dw, dJ/db)`: analytical gradients.
- `batch_gradient_descent(x, y, weight=0, bias=0, alpha=0.01, iterations=1000)`: returns weight, bias, and per-iteration cost history.
- `matrix_gradient_descent(...)`: same full-batch update expressed with a two-column design matrix and matrix multiplication.
- `mini_batch_gradient_descent(x, y, weight=0, bias=0, alpha=0.15, epochs=100, batch_size=32, seed=42)`: returns parameters and per-epoch full-training cost history.

Inputs to numerical routines must be aligned, non-empty one-dimensional arrays.

## Data

- `load_dataset(path=DEFAULT_DATASET)`: returns feature and target arrays.
- `split_data(x, y, train_fraction=0.8)`: returns x_train, x_test, y_train, y_test.
- `standardize(train, test)`: returns scaled arrays, training mean, and training standard deviation.

## Metrics

- `mean_squared_error(y_true, y_pred)`
- `r2_score(y_true, y_pred)`: raises an error when the target is constant.

## CLI

```text
python -m linear_regression [--data PATH] [--epochs N]
  [--learning-rate RATE] [--batch-size N] [--no-plots]
```
