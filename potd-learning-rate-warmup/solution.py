def learning_rate_warmup(eta: float, warmup_steps: int, step: int) -> float:
    """
    eta: base learning rate. warmup_steps (W): linear warmup length.
    step (s, >= 1): current training step.

    Return eta * min(s/W, sqrt(W/s)). No special-casing at s == W: the
    min already resolves the boundary correctly.
    """
    # TODO: compute both factors and take their minimum.
    warmup_factor = step / warmup_steps
    decay_factor = math.sqrt(warmup_steps / step)

    return eta * min(warmup_factor, decay_factor)
    pass
