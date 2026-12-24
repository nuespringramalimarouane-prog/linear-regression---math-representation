# Usage guide

## Standard run

After installing the project in editable mode, execute:

```powershell
python -m linear_regression
```

The command loads the bundled housing data, creates an ordered 80/20 train/test split, standardizes the living-area feature using training statistics, and fits the model with mini-batch gradient descent. It reports RMSE and R² for both partitions and opens the convergence and regression plots.

## Options

```powershell
python -m linear_regression --epochs 1200 --learning-rate 0.1 --batch-size 64
python -m linear_regression --data path/to/another.csv --no-plots
```

The CSV must contain numeric `sqft_living` and `price` columns.

## Importing the numerical API

```python
import numpy as np
from linear_regression.optimization import mini_batch_gradient_descent

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
weight, bias, history = mini_batch_gradient_descent(x, y, epochs=200)
```

See [API reference](API.md) for function contracts and [mathematics](MATHEMATICS.md) for derivations.
