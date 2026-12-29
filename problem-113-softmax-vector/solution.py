import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    """
    Convert a one-dimensional vector of logits into probabilities with the softmax function,
    computed stably by subtracting the maximum first.

    Returns:
        A float NumPy vector of the same length whose entries are positive and sum to 1.
    """
    arr = np.asarray(x, dtype=float)
    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)
