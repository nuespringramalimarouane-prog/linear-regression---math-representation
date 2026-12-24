"""Command-line experiment orchestration."""

import argparse

from .data import DEFAULT_DATASET, load_dataset, split_data, standardize
from .metrics import mean_squared_error, r2_score
from .optimization import mini_batch_gradient_descent, predict
from .visualization import plot_regression, plot_training_history


def main():
    parser = argparse.ArgumentParser(description="Fit linear regression with gradient descent.")
    parser.add_argument("--data", default=str(DEFAULT_DATASET), help="Housing CSV path.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    x, y = load_dataset(args.data)
    x_train, x_test, y_train, y_test = split_data(x, y)
    xtr, xte, mean, scale = standardize(x_train, x_test)
    weight, bias, history = mini_batch_gradient_descent(
        xtr, y_train, alpha=args.learning_rate, epochs=args.epochs, batch_size=args.batch_size
    )
    train_pred, test_pred = predict(xtr, weight, bias), predict(xte, weight, bias)
    print("\nModel evaluation\n----------------")
    print(f"Training samples : {len(x_train):,}")
    print(f"Test samples     : {len(x_test):,}")
    print(f"Weight           : {weight:,.4f}")
    print(f"Bias             : {bias:,.4f}")
    print(f"Train RMSE       : {mean_squared_error(y_train, train_pred) ** 0.5:,.2f}")
    print(f"Test RMSE        : {mean_squared_error(y_test, test_pred) ** 0.5:,.2f}")
    print(f"Train R²         : {r2_score(y_train, train_pred):.4f}")
    print(f"Test R²          : {r2_score(y_test, test_pred):.4f}")
    if not args.no_plots:
        plot_training_history(history)
        plot_regression(x_train, y_train, mean, scale, weight, bias)


if __name__ == "__main__":
    main()
