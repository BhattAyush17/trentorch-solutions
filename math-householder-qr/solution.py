import numpy as np
from numpy.typing import ArrayLike
from _load import load_solution

householder_vector = load_solution("math-householder-reflections").householder_vector
apply_householder = load_solution("math-householder-reflections").apply_householder


def householder_qr(a: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """
    a: m x n float array with m >= n

    Returns:
        (Q, R): Q is m x m and orthogonal, R is m x n with exact zeros
        below the diagonal, and Q @ R equals a. Uses one Householder
        mirror per column; skips a column whose mirror direction is zero.
        a must not be modified.
    """
    R = np.array(a, dtype=float, copy=True)
    m, n = R.shape
    Q = np.eye(m, dtype=float)

    for k in range(n):
        v = householder_vector(R[k:, k])
        if np.all(v == 0.0):
            continue

        R[k:, k:] = apply_householder(v, R[k:, k:])
        # Enforce exact zeros below the diagonal on the active column
        R[k + 1 :, k] = 0.0

        # Accumulate Q = H_0 H_1 ... H_{n-1} by applying H_k from the right:
        # (Q[:, k:] @ H_k)^T = H_k @ Q[:, k:].T
        Q[:, k:] = apply_householder(v, Q[:, k:].T).T

    return Q, R


def back_substitution(r: ArrayLike, y: ArrayLike) -> np.ndarray:
    """
    r: n x n upper-triangular float array with a nonzero diagonal
    y: 1D float array of length n

    Returns:
        The 1D array x with r @ x == y, found from the last row upward
        with a loop (do not call np.linalg.solve).
    """
    r_arr = np.asarray(r, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = r_arr.shape[0]
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        known = np.dot(r_arr[i, i + 1 :], x[i + 1 :])
        x[i] = (y_arr[i] - known) / r_arr[i, i]

    return x


def least_squares_qr(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """
    a: m x n float array with full column rank, m >= n
    b: 1D float array of length m

    Returns:
        The 1D array x of length n minimising the squared error of
        a @ x - b, using householder_qr and back_substitution. Do not form
        a.T @ a.
    """
    Q, R = householder_qr(a)
    n = R.shape[1]
    y = (Q.T @ np.asarray(b, dtype=float))[:n]
    return back_substitution(R[:n, :n], y)
