import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, y: ArrayLike) -> np.ndarray:
    """
    Fit ordinary least-squares linear regression **with an intercept** by solving the normal
    equations. Prepend a column of ones to `X`, then solve (tilde X^Ttilde X)beta=tilde X^T
    y.

    Returns:
        A NumPy vector with the intercept first, followed by one coefficient per feature.
        The Moore-Penrose pseudo-inverse is used, so perfectly collinear features do not
        crash.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if X_arr.ndim != 2:
        raise ValueError(f"Expected X to be 2D (n, d), got shape {X_arr.shape}")
    if y_arr.ndim != 1:
        raise ValueError(f"Expected y to be 1D (n,), got shape {y_arr.shape}")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Incompatible shapes: X has {X_arr.shape[0]} rows, "
            f"but y has length {y_arr.shape[0]}"
        )

    ones = np.ones((X_arr.shape[0], 1), dtype=float)
    X_tilde = np.hstack([ones, X_arr])

    return np.linalg.pinv(X_tilde.T @ X_tilde) @ (X_tilde.T @ y_arr)
