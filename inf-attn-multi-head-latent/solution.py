import numpy as np


def multi_head_latent_attention(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_DKV: np.ndarray,
    W_UK: np.ndarray,
    W_UV: np.ndarray,
    W_O: np.ndarray,
    n_heads: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    X: shape (seq_len, d_model)
    W_DKV: shape (d_model, d_latent)
    W_UK, W_UV: shape (d_latent, n_heads * d_head)

    Returns (output, latent_cache): output has shape (seq_len, d_model),
    latent_cache (= c) has shape (seq_len, d_latent).
    """

    seq_len, d_model = X.shape

    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

    d_head = d_model // n_heads

    c = X @ W_DKV

    Q = X @ W_Q

    K = c @ W_UK
    V = c @ W_UV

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

    return output, c
