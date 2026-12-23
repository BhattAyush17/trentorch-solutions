import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Replace the missing (`NaN`) entries of a numeric vector with the median of the observed
    entries.

    Returns:
        A new NumPy array; the input is not modified.
    """
    arr = np.array(x, dtype=float, copy=True)
    nan_mask = np.isnan(arr)

    if nan_mask.any():
        if nan_mask.all():
            return arr
        median = np.nanmedian(arr)
        arr[nan_mask] = median

    return arr
