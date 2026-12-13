def speculative_decoding_acceptance(p: float, q: float) -> float:
    """
    p: target distribution's probability for the proposed token.
    q: draft distribution's probability for the proposed token (q > 0).

    Return the standard speculative-decoding acceptance probability
    a(x) = min(1, p/q). Never return the raw ratio when it exceeds 1.
    """
    # TODO: return min(1.0, p / q).
    return min(1.0, p / q)
    pass
