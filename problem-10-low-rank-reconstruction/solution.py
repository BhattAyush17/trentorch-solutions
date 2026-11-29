import numpy as np

def solve(A, k):
    """Reconstruct A from its first k singular components using a truncated singular value decomposition."""
    A = np.asarray(A, dtype=float)
    
    U, S, VT = np.linalg.svd(A, full_matrices=False)
    
    return U[:, :k] @ np.diag(S[:k]) @ VT[:k, :]
    pass
