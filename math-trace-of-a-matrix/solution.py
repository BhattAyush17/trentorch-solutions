import numpy as np


def trace(A: np.ndarray) -> np.ndarray:
    """
    A: a square (n, n) NumPy array

    Returns:
        The sum of A's diagonal entries.
    """
    return np.trace(A)


def trace_of_product(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    A: shape (m, n)
    B: shape (n, m), so A @ B is a valid square (m, m) matrix

    Returns:
        trace(A @ B), computed WITHOUT forming the full product A @ B --
        use the cyclic-property shortcut instead.
    """
    return np.sum(A * B.T)
