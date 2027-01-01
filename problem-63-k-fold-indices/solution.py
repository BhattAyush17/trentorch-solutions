import numpy as np


def solve(n: int, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Split the indices 0,...,n-1 into `k` consecutive folds whose sizes differ by at most
    one, and build the train/test index pair for each fold. Fold i is the test set of split
    i and everything else is its training set. Assume k <= n.

    Returns:
        A list of `k` tuples `(train_indices, test_indices)` of NumPy arrays, in fold order.
        When n is not divisible by k the first n % k folds get one extra index
        (`np.array_split`).
    """
    indices = np.arange(n)
    folds = np.array_split(indices, k)

    splits = []
    for i, test_idx in enumerate(folds):
        other = folds[:i] + folds[i + 1 :]
        train_idx = np.concatenate(other) if other else np.empty(0, dtype=indices.dtype)
        splits.append((train_idx, test_idx))

    return splits
