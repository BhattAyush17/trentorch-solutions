def count_divisor_steps(n: int) -> int:
    """Return how many times `count += 1` runs."""
    # TODO: write your solution here
    import math

    if n <= 0:
        return 0
    k = math.isqrt(n)
    return 2 * sum(n // i for i in range(1, k + 1)) - k * k
    pass
