import numpy as np
from numpy.typing import ArrayLike


def solve(
    X: ArrayLike,
    y: ArrayLike,
    w: ArrayLike,
    lr: float,
    reg: float,
) -> np.ndarray:
    """
    Perform one linear-SVM subgradient step on the weights `w`. The objective is
    1/2|w|^2+regsum _imax(0, 1-y_i w * x_i) with labels in -1,+1 and no bias. Examples whose
    margin y_i w * x_i is at least 1 contribute nothing to the hinge part.

    Returns:
        The updated weights w-lr * g as a NumPy array, where g=w-regsum _i: y_iw *
        x_i<1y_ix_i. The input `w` is not modified.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=float)

    margins = y_arr * (X_arr @ w_arr)
    active = margins < 1.0


    g = w_arr - reg * (y_arr[active] @ X_arr[active])
    return w_arr - lr * g
    pass
