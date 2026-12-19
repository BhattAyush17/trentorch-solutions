import numpy as np


def solve(x):
    """Implement IQR Outlier Flagging from the mathematical contract in README.md."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D numeric sequence.")
    if arr.size == 0:
        raise IndexError("x cannot be empty.")

    q1, q3 = np.quantile(arr, [0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (arr < lower) | (arr > upper)
