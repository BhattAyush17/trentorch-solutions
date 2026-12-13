from typing import List, Tuple


def beam_search_tie(candidates: List[Tuple[int, float]], k: int) -> List[int]:
    """
    candidates: list of (id, score) pairs, scores are cumulative log
    probabilities (already summed, never normalized or re-softmaxed).

    Rank by descending score; break ties by ascending id. Return the
    ids of the first k entries in ranking order.
    """
    # TODO: sort by (-score, id) and return the first k ids.
    candidates.sort(key=lambda x: (-x[1], x[0]))
    return [candidate_id for candidate_id, score in candidates[:k]]
    pass
