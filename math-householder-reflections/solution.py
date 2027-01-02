import numpy as np
from numpy.typing import ArrayLike


def householder_vector(x: ArrayLike) -> np.ndarray:
    """
    x: 1D array of floats

    Returns:
        A 1D array v of the same length such that the reflection across
        the plane perpendicular to v sends x to
        [-sign(x[0]) * norm(x), 0, ..., 0], with sign(0) = 1. Returns the
        zero vector when x is the zero vector. x must not be modified.
    """
    x_arr = np.array(x, dtype=float, copy=True)
    norm_x = np.linalg.norm(x_arr)

    if norm_x == 0.0:
        return np.zeros_like(x_arr)

    sign = 1.0 if x_arr[0] >= 0.0 else -1.0
    v = x_arr.copy()
    v[0] += sign * norm_x
    return v


def householder_matrix(v: ArrayLike) -> np.ndarray:
    """
    v: 1D array of floats, the mirror direction

    Returns:
        The n x n matrix I - 2 v v^T / (v^T v). Returns the identity when
        v is the zero vector.
    """
    v_arr = np.asarray(v, dtype=float)
    n = v_arr.shape[0]
    vv = np.dot(v_arr, v_arr)

    if vv == 0.0:
        return np.eye(n, dtype=float)

    return np.eye(n, dtype=float) - (2.0 / vv) * np.outer(v_arr, v_arr)


def apply_householder(v: ArrayLike, a: ArrayLike) -> np.ndarray:
    """
    v: 1D array of floats, the mirror direction
    a: 1D vector or 2D matrix with len(v) rows

    Returns:
        The reflection of a (each column, for a matrix) with the same
        shape as a, computed without building the n x n matrix. Returns a
        copy of a when v is the zero vector. v and a must not be modified.
    """
    v_arr = np.asarray(v, dtype=float)
    a_arr = np.array(a, dtype=float, copy=True)
    vv = np.dot(v_arr, v_arr)

    if vv == 0.0:
        return a_arr

    beta = 2.0 / vv
    if a_arr.ndim == 1:
        return a_arr - beta * np.dot(v_arr, a_arr) * v_arr
    return a_arr - beta * np.outer(v_arr, v_arr @ a_arr)
