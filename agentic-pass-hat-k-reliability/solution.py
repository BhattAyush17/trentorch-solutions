def pass_hat_k(n: int, c: int, k: int) -> float:
    """Probability that k randomly chosen trials (out of n, with c successes) all succeed."""
    if n < 0 or c < 0 or k < 0 or c > n:
        raise ValueError(f"Invalid inputs: n={n}, c={c}, k={k}")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if c < k:
        return 0.0
    if k == 0:
        return 1.0

    prob = 1.0
    for i in range(k):
        prob *= (c - i) / (n - i)
    return prob


def mean_pass_hat_k(ns: list[int], cs: list[int], k: int) -> float:
    """Average pass^k over tasks."""
    if len(ns) != len(cs):
        raise ValueError(f"Length mismatch: len(ns)={len(ns)} != len(cs)={len(cs)}")
    if not ns:
        raise ValueError("Input lists cannot be empty")

    return sum(pass_hat_k(n, c, k) for n, c in zip(ns, cs)) / len(ns)
