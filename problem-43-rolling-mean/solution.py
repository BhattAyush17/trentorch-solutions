import numpy as np


def solve(x, window):
    """Implement Rolling Mean from the mathematical contract in README.md."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D sequence.")
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer.")
    n = arr.shape[0]
    if window > n:
        raise ValueError("window cannot exceed the length of x.")
    out = np.full(n, np.nan, dtype=np.float64)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out
