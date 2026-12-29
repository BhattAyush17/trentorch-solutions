import numpy as np
from numpy.typing import ArrayLike


def solve(y: ArrayLike, pred: ArrayLike) -> float:
    """
    Compute the mean squared error between targets `y` and predictions `pred`.

    Returns:
        A non-negative float.
    """
    y_arr = np.asarray(y, dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    if y_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: {y_arr.shape} vs {pred_arr.shape}")
    return float(np.mean((y_arr - pred_arr) ** 2))
    pass
