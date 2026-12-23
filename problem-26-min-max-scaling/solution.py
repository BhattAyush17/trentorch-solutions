import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike) -> np.ndarray:
    """
    Scale each feature (column) of a matrix into [0, 1] using that column's minimum and
    maximum.

    Returns:
        A NumPy array of the same shape. A constant column has no range, so it maps to all
        zeros.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("X must be a non-empty 2D array.")

    col_min = np.min(arr, axis=0, keepdims=True)
    col_max = np.max(arr, axis=0, keepdims=True)
    col_range = col_max - col_min

    safe_range = np.where(col_range == 0.0, 1.0, col_range)
    scaled = (arr - col_min) / safe_range
    return np.where(col_range == 0.0, 0.0, scaled)
