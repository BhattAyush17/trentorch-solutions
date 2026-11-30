import numpy as np


def smoothed_probabilities(counts: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Add-alpha smoothing. Returns an array of the same shape whose rows
    each sum to 1: (counts + alpha) / (row total + alpha * V).
    """
    smoothed = counts + alpha
    row_totals = smoothed.sum(axis=1, keepdims=True)
    probabilities = smoothed / row_totals

    return probabilities
