def count_doubling_steps(n: int) -> int:
    """
    n: int

    Returns int: how many times the loop body runs.
    """
    count = 0
    i = 1
    while i < n:
        i *= 2
        count += 1
    return count
