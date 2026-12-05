import numpy as np


def multi_head_attention(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    W_O: np.ndarray,
    n_heads: int,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    X: shape (seq_len, d_model)
    W_Q, W_K, W_V, W_O: shape (d_model, d_model)
    n_heads: d_model must be divisible by n_heads

    Returns output of shape (seq_len, d_model).
    """
    # TODO: Split X's projections into n_heads heads, run scaled
    # dot-product attention independently per head, concatenate, then
    # apply W_O. See Theory for the reshape/transpose trick that avoids
    # a Python loop over heads.
    
    seq_len, d_model = X.shape

    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

    d_head = d_model // n_heads

    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    
    Q = Q.reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)
    K = K.reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)
    V = V.reshape(seq_len, n_heads, d_head).transpose(1, 0, 2)

   
    scores = Q @ K.transpose(0, 2, 1)

    
    scores = scores / np.sqrt(d_head)

 
    if mask is not None:
        scores = np.where(mask == 1, scores, -np.inf)

    
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

   
    head_outputs = weights @ V

  
    concatenated = head_outputs.transpose(1, 0, 2).reshape(seq_len, d_model)

    
    output = concatenated @ W_O

    return output
    pass
