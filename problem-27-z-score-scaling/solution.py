import numpy as np


def solve(X):
    # TODO: Standardize each column using its mean and standard deviation.
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if arr.size == 0:
        return arr.copy()

    means = np.mean(arr, axis=0)
    stds = np.std(arr, axis=0)

    safe_stds = np.where(stds == 0.0, 1.0, stds)
    return (arr - means) / safe_stds
