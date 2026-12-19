from typing import Optional, Tuple


def multi_head_dimension_check(d: int, h: int) -> Optional[Tuple[int, int]]:
    """
    d: hidden size. h: head count.

    Valid iff d % h == 0. If invalid, return None.
    If valid, return (head_dim, total_params) where head_dim = d // h
    and total_params = 4 * d**2 (four D->D projections, independent
    of head count: never multiply by h again).
    """
    # TODO: validate divisibility, then compute head_dim and total_params.
    if h == 0 or d % h != 0:
        return None
    head_dim = d // h
    total_params = 4 * d**2
    return (head_dim, total_params)
    pass
