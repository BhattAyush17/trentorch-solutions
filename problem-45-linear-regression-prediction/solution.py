import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, w: ArrayLike, b: float) -> np.ndarray:
    """
    Compute the predictions of a linear model: hat y=Xw+b, where `X` is an n x d matrix, `w`
    a length-d weight vector and `b` a scalar bias.

    Returns:
        A NumPy array of n predictions.
    """
    X_arr = np.asarray(X, dtype=float)
    w_arr = np.asarray(w, dtype=float)

    if X_arr.ndim != 2:
        raise ValueError(f"Expected X to be 2D (n, d), got shape {X_arr.shape}")
    if w_arr.ndim != 1:
        raise ValueError(f"Expected w to be 1D (d,), got shape {w_arr.shape}")
    if X_arr.shape[1] != w_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes: X has {X_arr.shape[1]} features, "
            f"but w has length {w_arr.shape[0]}"
        )

    return X_arr @ w_arr + b
