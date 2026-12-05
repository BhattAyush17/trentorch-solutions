import numpy as np


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Q: shape (seq_len_q, d_k)
    K: shape (seq_len_k, d_k)
    V: shape (seq_len_k, d_v)
    mask: optional 0/1 array broadcastable to (seq_len_q, seq_len_k)

    Returns (output, weights): output has shape (seq_len_q, d_v), weights
    has shape (seq_len_q, seq_len_k) and each row sums to 1.
    """


    scores = Q @ K.T

    d_k = Q.shape[-1]
    scores = scores / np.sqrt(d_k)

    if mask is not None:
        scores = np.where(mask == 1, scores, -np.inf)


    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


    output = weights @ V

    return output, weights
