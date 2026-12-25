from typing import Any
import numpy as np


def joint_probability(x: Any, parents: list[tuple], cpts: list[np.ndarray]) -> float:
    """
    Product over nodes of cpts[i][(parent values in order) + (x[i],)].
    Raise ValueError for length mismatch, wrong table rank, unnormalized rows,
    or an out-of-range value.
    """
    n = len(parents)
    if len(x) != n or len(cpts) != n:
        raise ValueError(
            f"Length mismatch: len(x)={len(x)}, len(parents)={n}, len(cpts)={len(cpts)}"
        )

    prob = 1.0
    for i, (pa, raw_cpt) in enumerate(zip(parents, cpts)):
        cpt = np.asarray(raw_cpt, dtype=float)
        expected_ndim = len(pa) + 1
        if cpt.ndim != expected_ndim:
            raise ValueError(
                f"Node {i}: expected CPT rank {expected_ndim}, got {cpt.ndim}"
            )

        if not np.all(np.isfinite(cpt)) or np.any(cpt < 0):
            raise ValueError(f"Node {i}: CPT contains invalid (negative or non-finite) entries")

        if not np.allclose(cpt.sum(axis=-1), 1.0):
            raise ValueError(f"Node {i}: CPT rows do not sum to 1")

        
        for p in pa:
            if not (0 <= p < n):
                raise ValueError(f"Node {i}: parent index {p} out of range [0, {n - 1}]")

        
        idx = tuple(int(x[p]) for p in pa) + (int(x[i]),)
        for axis, (val, dim_size) in enumerate(zip(idx, cpt.shape)):
            if not (0 <= val < dim_size):
                raise ValueError(
                    f"Node {i}: value {val} out of range [0, {dim_size - 1}] for axis {axis}"
                )

        prob *= float(cpt[idx])

    return prob
