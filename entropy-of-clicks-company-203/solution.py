import numpy as np


def solve(p):
    """Implement entropy-of-clicks from the mathematical contract in README.md."""
    probs = np.asarray(p, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("p must be a non-empty 1D probability distribution.")
    if np.any(probs < 0.0) or not np.isclose(np.sum(probs), 1.0, atol=1e-6):
        raise ValueError("Probabilities must be non-negative and sum to 1.")

    positive = probs[probs > 0.0]
    entropy = -np.sum(positive * np.log2(positive))
    return float(entropy)
