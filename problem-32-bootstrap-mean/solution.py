import numpy as np


def solve(x, B=1000, alpha=0.05, seed=0):
    """Implement Bootstrap Mean from the mathematical contract in README.md."""

    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)

    n = len(x)
    bootstrap_means = []

    for _ in range(B):
        sample = rng.choice(x, size=n, replace=True)
        bootstrap_means.append(np.mean(sample))

    low, high = np.quantile(
        bootstrap_means,
        [alpha / 2, 1 - alpha / 2]
    )

    return float(low), float(high)
