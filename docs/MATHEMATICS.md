# Mathematical foundations

## One-feature hypothesis

For one feature, the model predicts:

    y_hat = wx + b

The half mean-squared-error objective is:

    J(w,b) = (1 / 2m) sum (wx(i) + b - y(i))^2

Its gradients are:

    dJ/dw = (1/m) sum (wx(i) + b - y(i))x(i)
    dJ/db = (1/m) sum (wx(i) + b - y(i))

## Multi-feature hypothesis

With p features, the model becomes:

    y_hat(i) = b + sum(j=1..p) w(j)x(i,j)

The implementation adds an intercept column to the design matrix and applies full-batch gradient descent. The regularized objective is:

    J(w,b) = (1 / 2m) ||X theta - y||^2 + (lambda / 2)||w||^2

The intercept is not regularized. Features and target are standardized using training-only statistics, making optimization numerically better conditioned. ZIP code is one-hot encoded so the model does not assume that adjacent ZIP numbers imply nearby or similarly priced locations.

## Why the cost curve is stable

The previous default used mini-batch updates. Mini-batch optimization can produce a fluctuating trajectory even when the overall trend is improving. The default multi-feature model now uses full-batch updates and records the objective on the complete training set after every update. A spectral bound limits the learning rate to a stable range, producing a smooth, reproducible convergence curve.

## Evaluation

R² is computed on a held-out test partition:

    R² = 1 - sum(y - y_hat)^2 / sum(y - mean(y))^2

It measures the fraction of test-target variance explained by the model. It is not the percentage of predictions that are exactly correct.
