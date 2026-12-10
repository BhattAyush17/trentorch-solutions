import numpy as np


def solve(A, B):
    # TODO: Return P(A|B) = sum(A & B) / sum(B), or 0.0 when sum(B) is 0.
    A = np.asarray(A, dtype=bool)
    B = np.asarray(B, dtype=bool)

    denominator = np.sum(B)

    if denominator == 0:
        return 0.0

    return np.sum(A & B) / denominator
    pass
