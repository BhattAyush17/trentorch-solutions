import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, W: ArrayLike, b: ArrayLike) -> np.ndarray:
    """
    Compute the forward pass of a dense (fully connected) layer for a batch: Y=XW+b, where
    `X` is n x d_in, `W` is d_in x d_out and `b` has length d_out.

    Returns:
        An n x d_out NumPy array.
    """
    X_arr = np.asarray(X, dtype=float)
    W_arr = np.asarray(W, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    return X_arr @ W_arr + b_arr
    pass
