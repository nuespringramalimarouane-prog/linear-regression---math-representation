# Architecture

## Design goals

Separate experiment orchestration from numerical implementation. Modules have focused responsibilities; importing the package does not train a model or open figures.

| Module | Responsibility |
|---|---|
| `data` | CSV loading, validation, splitting, standardization |
| `optimization` | Prediction, objective, gradients, loop/vectorized/matrix/mini-batch optimizers |
| `model` | Minimal linear-model abstraction |
| `metrics` | MSE and R² |
| `visualization` | Convergence and fitted-line plots |
| `cli` | Arguments, experiment orchestration, reporting |
| `__main__` | `python -m linear_regression` entry point |

## Data flow

1. Load and validate `sqft_living` and `price`.
2. Split aligned observations into training and test partitions.
3. Fit feature mean and standard deviation on training data only.
4. Train with shuffled mini-batches.
5. Evaluate both partitions with RMSE and R².
6. Plot convergence and the fitted line in original feature units.

## Engineering decisions

- No training, plotting, or file writes at import time.
- A local NumPy random generator makes mini-batch order reproducible.
- Test values never contribute to scaling statistics.
- The loop, vectorized, and matrix formulations remain independently available for mathematical comparison.
- Root-level modules remain as compatibility wrappers for the original exercise.
- NumPy, pandas, and Matplotlib serve focused numerical, data, and plotting tasks.
