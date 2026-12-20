def count_halving_steps(n: int) -> int:
    """Return how many times the loop body runs."""
    # TODO: write your solution here
    return n.bit_length() - 1 if n > 1 else 0
    pass
