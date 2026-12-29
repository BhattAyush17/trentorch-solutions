import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Apply the logistic sigmoid 1 / (1 + exp(-x)) element-wise
    without overflowing for large positive or negative logits.

    Returns:
        A float NumPy array of the same shape with values in [0, 1].
    """
    arr = np.asarray(x, dtype=float)
    z = np.exp(-np.abs(arr))
    return np.where(arr >= 0, 1.0, z) / (1.0 + z)
