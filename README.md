# Linear Regression Lab

A reproducible, educational NumPy implementation of linear regression and gradient descent. The project starts with a one-feature model that can be followed by hand, then extends the same mathematics to a multivariate King County housing model.

> Educational experiment, not a production house-price valuation service.

## What it demonstrates

- Scalar linear regression, half mean-squared error, analytical gradients, and parameter updates.
- Loop-based, vectorized, matrix, and mini-batch gradient descent for the original one-feature exercise.
- Multi-feature linear regression trained with deterministic full-batch gradient descent.
- ZIP-code one-hot encoding and training-only feature standardization.
- Reproducible shuffled train/test evaluation, RMSE, and R².
- A smooth full-batch cost-convergence plot and held-out prediction diagnostics.

## Quick start

Python 3.10+

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -e ".[dev]"
    python -m linear_regression

Run headlessly or customize training:

    python -m linear_regression --no-plots
    python -m linear_regression --epochs 2500 --learning-rate 0.05

## Model and evaluation

The default experiment uses 17 numerical house attributes plus one-hot encoded ZIP code (87 columns for the bundled dataset). IDs and the single-year sale-date field are excluded. The dataset is split reproducibly into 80% training and 20% test observations; all scaling statistics are learned from training data only.

On the fixed seed-42 split, the multi-feature gradient-descent model reaches approximately **0.81 test R²**. Exact metrics are printed when the project runs. This is a held-out result for this dataset and split, not a guarantee of future-market performance.

The original one-feature API (sqft_living → price) remains available for learning and comparison. Its lower score is expected: living area alone cannot explain neighborhood, quality, condition, waterfront, and other price differences.

## Repository layout

    linear-regression-lab/
    ├── data/kc_house_data.csv
    ├── docs/
    ├── src/linear_regression/
    ├── tests/
    ├── gradient_descent.py
    ├── main.py
    ├── pyproject.toml
    └── requirements.txt

## Dataset provenance and limitations

The bundled CSV is the 21,613-row, 21-column King County house-sales dataset covering sales in 2014–2015. The full source data was restored from a public mirror: [Hugging Face dataset file](https://huggingface.co/irridileepkumar/real/resolve/main/kc_house_data.csv). The widely used original dataset is also distributed through [Kaggle: House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction). Preserve the original publisher's attribution and check the source terms before redistributing the data.

The model is linear in its engineered inputs and does not capture every nonlinear interaction. Results describe this historical dataset only; they should not be interpreted as current property valuations.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Mathematical foundations](docs/MATHEMATICS.md)
- [API reference](docs/API.md)
- [Development guide](docs/DEVELOPMENT.md)
