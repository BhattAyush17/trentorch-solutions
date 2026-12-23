import numpy as np


def solve(keys, values):
    """Implement Group Aggregation (mean per group) from README.md."""
    k = np.asarray(keys)
    v = np.asarray(values, dtype=np.float64)

    if k.shape != v.shape:
        raise ValueError("keys and values must have the same shape.")
    if k.size == 0:
        return {}

    sums = {}
    counts = {}
    for key, val in zip(k, v):
        py_key = key.item() if isinstance(key, np.generic) else key
        sums[py_key] = sums.get(py_key, 0.0) + float(val)
        counts[py_key] = counts.get(py_key, 0) + 1

    return {key: sums[key] / counts[key] for key in sums}
