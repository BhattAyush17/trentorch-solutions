import numpy as np


def solve(x):
    """Implement distance-normalized-features from the mathematical contract in README.md."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError("x must be a 1D vector or 2D feature matrix.")
    if arr.size == 0:
        raise ValueError("x cannot be empty.")

    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0.0 else np.zeros_like(arr)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0.0)
