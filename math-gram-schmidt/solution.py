import numpy as np


def gram_schmidt(vectors: list[np.ndarray]) -> list:
    """
    vectors: a list of 1D NumPy arrays, all the same length, guaranteed
             linearly independent

    Returns:
        A list of the same length: an orthonormal basis (unit length,
        mutually perpendicular) spanning the same space, built by
        processing vectors in the given order.
    """
    basis: list[np.ndarray] = []

    for v in vectors:
        u = np.array(v, dtype=float)
        for q in basis:
            u -= np.dot(u, q) * q
        basis.append(u / np.linalg.norm(u))

    return basis
    pass
