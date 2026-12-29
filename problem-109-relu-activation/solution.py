import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Apply the ReLU activation element-wise: max(0,x).

    Returns:
        A NumPy array of the same shape: negative values become 0, others are unchanged.
    """
    arr = np.asarray(x)
    return np.asarray(np.maximum(arr, 0))
