"""Loop-based reference implementation for teaching gradient descent."""


def dj_wb_cal(x, y, w, b):
    if len(x) != len(y) or not len(x):
        raise ValueError("x and y must have the same non-zero length.")
    dw = db = 0.0
    for feature, target in zip(x, y, strict=False):
        error = w * feature + b - target
        dw += error * feature
        db += error
    return dw / len(x), db / len(x)


def gradient_descent(x, y, w_init=0.0, b_init=0.0, alpha=0.01, num_iters=1000):
    if alpha <= 0 or num_iters <= 0:
        raise ValueError("alpha and num_iters must be positive.")
    w, b = float(w_init), float(b_init)
    for _ in range(num_iters):
        dw, db = dj_wb_cal(x, y, w, b)
        w, b = w - alpha * dw, b - alpha * db
    return w, b


def batch_gradient_descent(x, y, w_init=0.0, b_init=0.0, alpha=0.01, num_iters=1000):
    return gradient_descent(x, y, w_init, b_init, alpha, num_iters)
