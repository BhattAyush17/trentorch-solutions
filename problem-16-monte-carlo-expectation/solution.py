import numpy as np

def solve(f, samples):
    # TODO: Return the mean of f applied to the samples.
    return np.mean([f(x) for x in samples])
    pass
