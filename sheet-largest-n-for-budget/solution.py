import math


def largest_n(growth: str, budget: int) -> int:
    """
    growth: str
    budget: int

    Returns int: the largest n whose cost is at most budget, or 0 if none.
    """
    if budget < 0:
        return 0

    g = growth.lower().replace(" ", "")

    def log2_floor(n: int) -> int:
        return n.bit_length() - 1

    def cost(n: int) -> int:
        if g in ("1", "o(1)", "const", "constant"):
            return 1
        if g in ("logn", "log", "o(logn)", "log2n"):
            return log2_floor(n)
        if g in ("n", "o(n)", "linear"):
            return n
        if g in ("nlogn", "n*logn", "o(nlogn)", "nlog2n"):
            return n * log2_floor(n)
        if g in ("n^2", "n**2", "n2", "o(n^2)", "o(n2)", "quadratic"):
            return n * n
        if g in ("n^3", "n**3", "n3", "o(n^3)", "o(n3)", "cubic"):
            return n * n * n
        if g in ("2^n", "2**n", "o(2^n)", "exp", "exponential"):
            return 1 << n
        if g in ("n!", "o(n!)", "factorial"):
            return math.factorial(n)
        raise ValueError(f"Unknown growth class: {growth}")

    if g in ("1", "o(1)", "const", "constant"):
        return budget if budget >= 1 else 0

    if g in ("logn", "log", "o(logn)", "log2n"):
        return (1 << (budget + 1)) - 1

    if cost(1) > budget:
        return 0

  
    lo, hi = 1, 2
    while cost(hi) <= budget:
        lo = hi
        hi *= 2

 
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1

    return lo
