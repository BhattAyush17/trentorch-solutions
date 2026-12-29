import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Apply the hyperbolic tangent activation element-wise.

    Returns:
        A float NumPy array of the same shape with values in (-1, 1).
    """
    arr = np.asarray(x, dtype=float)
    return np.asarray(np.tanh(arr))
