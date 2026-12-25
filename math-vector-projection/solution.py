import numpy as np
from typing import Any


def project(a: np.ndarray, b: np.ndarray) -> Any:
    """
    a, b: 1D NumPy arrays of the same length; b is never the zero vector

    Returns:
        The projection of a onto b: the component of a pointing along
        b's direction, as a vector (a scaled copy of b).
    """
    return (np.dot(a, b) / np.dot(b, b)) * b


def orthogonal_component(a: np.ndarray, b: np.ndarray) -> Any:
    """
    a, b: same as project(a, b)

    Returns:
        The component of a perpendicular to b -- what's left of a after
        removing its projection onto b.
    """
    return a - project(a, b)
