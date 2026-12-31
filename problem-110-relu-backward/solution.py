import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Compute the derivative mask of ReLU: 1 where the input is strictly positive and 0
    elsewhere (including at 0).

    Returns:
        A float NumPy array of `0.0` and `1.0` with the same shape as `x`.
    """
    arr = np.asarray(x)
    return (arr > 0).astype(float)
    pass
