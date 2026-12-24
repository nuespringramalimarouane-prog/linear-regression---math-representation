# Linear Regression Lab

A reproducible educational machine-learning project that explains **linear regression from first principles**. It implements gradient descent, compares loop-based and vectorized computation, and trains a one-feature model on a real-estate dataset.

> Educational implementation only; this is not a production house-price valuation service.

## What it demonstrates

- Linear prediction, half mean-squared error, analytical gradients, and parameter updates.
- Full-batch gradient descent with explicit loops and NumPy vectorization.
- Mini-batch optimization with shuffled, reproducible batches.
- Training-only feature standardization to prevent test-set leakage.
- Held-out evaluation using RMSE and R².
- Cost convergence and fitted regression visualizations.

## Quick start

**Python 3.10+**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m linear_regression
```

Run headlessly or customize training:

```powershell
python -m linear_regression --no-plots
python -m linear_regression --epochs 1200 --learning-rate 0.1 --batch-size 64
python -m linear_regression --data data/kc_house_data.csv --no-plots
```

## Repository layout

```text
linear-regression-lab/
├── data/kc_house_data.csv
├── docs/
│   ├── API.md
│   ├── ARCHITECTURE.md
│   ├── DEVELOPMENT.md
│   └── MATHEMATICS.md
├── src/linear_regression/
│   ├── cli.py
│   ├── data.py
│   ├── metrics.py
│   ├── model.py
│   ├── optimization.py
│   └── visualization.py
├── tests/
├── gradient_descent.py
├── main.py
├── pyproject.toml
└── requirements.txt
```

The root-level exercise modules remain as compatibility entry points. New code should import from the `linear_regression` package.

## Learning path

1. Start with [the mathematical foundations](docs/MATHEMATICS.md).
2. Trace the explicit loop implementation in `gradient_descent.py`.
3. Compare it with vectorized and mini-batch implementations in `src/linear_regression/optimization.py`.
4. Follow the pipeline in [the architecture guide](docs/ARCHITECTURE.md).
5. Run the [development checks](docs/DEVELOPMENT.md).

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Mathematics](docs/MATHEMATICS.md) · [API reference](docs/API.md) · [Development](docs/DEVELOPMENT.md)

## Dataset and limitations

The bundled King County housing data models sale price from living area (`sqft_living`). The experiment uses a deterministic ordered 80/20 split; feature scaling is fitted only on training observations. Preserve the dataset's provenance and applicable license when redistributing it. The model uses one feature and a linear hypothesis, so it does not capture location, property condition, nonlinear effects, or market changes. Metrics describe this split only and are not a deployment guarantee.
