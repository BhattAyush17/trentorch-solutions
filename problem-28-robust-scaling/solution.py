import numpy as np


def solve(X):
    # TODO: Scale each column using its median and interquartile range.
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if arr.size == 0:
        raise IndexError("X cannot be empty.")

    medians = np.median(arr, axis=0)
    q1 = np.quantile(arr, 0.25, axis=0)
    q3 = np.quantile(arr, 0.75, axis=0)
    iqr = q3 - q1

    
    safe_iqr = np.where(iqr == 0.0, 1.0, iqr)
    return (arr - medians) / safe_iqr
