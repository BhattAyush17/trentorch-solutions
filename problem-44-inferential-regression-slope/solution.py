import numpy as np


def solve(x, y):
    """Implement Inferential Regression Slope from the mathematical contract in README.md."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length.")
    if x.shape[0] < 2:
        raise ValueError("At least 2 points are required.")
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    dx = x - x_mean
    dy = y - y_mean
    s_xx = np.dot(dx, dx)
    if s_xx == 0.0:
        raise ValueError("Slope is undefined when all x values are equal.")
    slope = np.dot(dx, dy) / s_xx
    intercept = y_mean - slope * x_mean
    return (float(slope), float(intercept))
