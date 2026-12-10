import numpy as np


def solve(grad, direction):
    """Implement Directional Derivative from the mathematical contract in README.md."""
    grad = np.asarray(grad, dtype=float)
    direction = np.asarray(direction, dtype=float)

    norm = np.linalg.norm(direction)

    if norm == 0:
        return 0.0

    direction = direction / norm

    return float(np.dot(grad, direction))
