from typing import Dict, List, Tuple


def tokenizers_unknown_id_trap(
    vocab: Dict[str, int], unk_id: int, tokens: List[str]
) -> Tuple[List[int], int]:
    """
    vocab: token -> ID (0 is a valid assigned ID, not a sentinel).
    unk_id: the designated ID for tokens absent from vocab.
    tokens: the sequence to encode.

    Encode each token to vocab[token] if present, else to unk_id.
    Count unknown occurrences (repeats count repeatedly). Never
    default a missing lookup to 0 instead of unk_id.
    Return (encoded, unknown_count).
    """
    # TODO: look up each token, falling back to unk_id, and count unknowns.
    encoded = []
    unknown_count = 0

    for token in tokens:
        if token in vocab:
            encoded.append(vocab[token])
        else:
            encoded.append(unk_id)
            unknown_count += 1

    return encoded, unknown_count
