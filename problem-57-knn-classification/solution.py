from collections import Counter
import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, labels: ArrayLike, q: ArrayLike, k: int) -> int | str:
    """
    Predict the class of a query point by a majority vote among its `k` nearest training
    rows (squared Euclidean distance). Distance ties are resolved in favour of the earlier
    training row, and a tied vote goes to the class that sorts first.

    Returns:
        The winning class label, taken from `labels`.
    """
    X_arr = np.asarray(X, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    labels_list = list(labels)

    dists = np.sum((X_arr - q_arr) ** 2, axis=1)
   
    nearest_idx = np.argsort(dists, kind="stable")[:k]

    counts = Counter(labels_list[i] for i in nearest_idx)
    
    return min(counts, key=lambda label: (-counts[label], label))
