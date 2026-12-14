import numpy as np


def solve(y, test_size=0.2, seed=0):
    """Implement Stratified Split from the mathematical contract in README.md."""

    y = np.asarray(y)
    rng = np.random.default_rng(seed)

    train_idx = []
    test_idx = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)

        n_test = int(len(idx) * test_size)

        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    train_idx = np.sort(np.array(train_idx, dtype=int))
    test_idx = np.sort(np.array(test_idx, dtype=int))

    return train_idx, test_idx
