import numpy as np


def solve(x):
    """Implement Mean Imputation from the mathematical contract in README.md."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()

    result = arr.copy()
    mask = np.isnan(result)

    if mask.all():
        raise ValueError("Cannot perform mean imputation when all values are NaN.")

    mean_val = np.nanmean(result)
    result[mask] = mean_val
    return result
