from typing import List, Optional, Tuple


def data_leakage_detector(
    records: List[Tuple[int, float]], cutoff: int
) -> Tuple[int, int, Optional[float], Optional[float]]:
    """
    records: list of (timestamp, target) pairs, in original order.
    cutoff: C.

    A record belongs to training iff timestamp < C (strict), else to
    test. Do not shuffle or sort. Return (train_count, test_count,
    train_mean, test_mean); a mean is None when its partition is
    empty.
    """
    # TODO: partition by strict timestamp < cutoff, compute counts/means.
    train = [target for timestamp, target in records if timestamp < cutoff]
    test = [target for timestamp, target in records if timestamp >= cutoff]

    train_count = len(train)
    test_count = len(test)

    train_mean = sum(train) / train_count if train_count else None
    test_mean = sum(test) / test_count if test_count else None

    return train_count, test_count, train_mean, test_mean
    pass
