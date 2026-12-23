import numpy as np


def solve(X):
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if arr.size == 0 or arr.shape[0] < 2:
        raise ValueError("X must have at least 2 rows to compute correlation.")

    centered = arr - np.mean(arr, axis=0)
    stds = np.std(arr, axis=0)
    safe_stds = np.where(stds == 0.0, 1.0, stds)
    standardized = centered / safe_stds

    corr = (standardized.T @ standardized) / arr.shape[0]
    corr = np.clip(corr, -1.0, 1.0)

    zero_std = stds == 0.0
    corr[zero_std, :] = np.nan
    corr[:, zero_std] = np.nan

    return corr
