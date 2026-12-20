import numpy as np


def matrices_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    w_init=0,
    b_init=0,
    alpha=0.15,
    num_iters=1000
):
    cost_history = []

    theta = np.array([w_init, b_init], dtype=float)

    x_reshaped = np.column_stack((x, np.ones_like(x)))

    n = len(y)

    for i in range(num_iters):

        # Predictions
        predictions = x_reshaped @ theta

        # Errors
        errors = predictions - y

        # Gradient
        g_theta = (1 / n) * (x_reshaped.T @ errors)

        # Parameter update
        theta -= alpha * g_theta

        # Cost calculation using updated parameters
        predictions = x_reshaped @ theta
        errors = predictions - y

        cost = (1 / (2 * n)) * np.sum(errors ** 2)

        cost_history.append(cost)

        if i % 100 == 0:
            print(
                f"Iteration {i}: "
                f"w={theta[0]:.4f}, "
                f"b={theta[1]:.4f}, "
                f"cost={cost:.4f}"
            )

    return theta[0], theta[1], cost_history
