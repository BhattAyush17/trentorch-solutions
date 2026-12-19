import numpy as np


def solve(values, categories):
    """Implement One-Hot Encode Categories from the mathematical contract in README.md."""
    cats = list(categories)
    if len(cats) == 0:
        raise ValueError("categories cannot be empty.")

    vals = list(values)
    out = np.zeros((len(vals), len(cats)), dtype=np.float64)

    cat_to_idx = {c: i for i, c in enumerate(cats)}
    for row_idx, v in enumerate(vals):
        if v in cat_to_idx:
            out[row_idx, cat_to_idx[v]] = 1.0

    return out
