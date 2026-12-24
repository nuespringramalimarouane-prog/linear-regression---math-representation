# Architecture

## Design goals

Keep the numerical implementation independently testable and preserve the original scalar exercises while making the default experiment a useful multi-feature regression.

| Module | Responsibility |
|---|---|
| data | CSV validation, feature construction, splitting, standardization |
| optimization | Scalar optimizers and multivariate full-batch gradient descent |
| model | Minimal one-feature linear-model abstraction |
| metrics | MSE and R² |
| visualization | Cost convergence and held-out prediction diagnostics |
| cli | Arguments, experiment orchestration, reporting |

## Default data flow

1. Load the full King County CSV.
2. Select numeric house attributes and one-hot encode ZIP code; exclude identifiers and sale date.
3. Shuffle once with a fixed seed and split 80/20.
4. Fit feature and target scaling on training data only.
5. Run full-batch gradient descent on standardized values.
6. Convert predictions back to price units and evaluate train/test RMSE and R².
7. Plot the full-training-set objective and held-out actual-versus-predicted diagnostics.

## Engineering decisions

- The test partition is not used for scaling or parameter fitting.
- Full-batch cost is recorded after every parameter update. This avoids the noisy mini-batch trajectory that made the previous plot look random.
- A conservative step size is bounded using the largest eigenvalue of the design-matrix Gram matrix.
- ZIP code is treated as a categorical feature, not as a numeric distance.
- The one-feature loop, vectorized, matrix, and mini-batch implementations remain available for mathematical comparison.
- No training, plotting, or file writes occur at import time.
