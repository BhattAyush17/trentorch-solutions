import numpy as np


def bigram_counts(words: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    Returns (counts, itos). `itos` is ['.'] plus the sorted distinct
    characters of all words. counts[i, j] is how often itos[j] directly
    followed itos[i] when every word is wrapped as '.' + word + '.'.
    """
    chars = sorted(set(''.join(words)))
    itos = ['.'] + chars
    stoi = {ch: i for i, ch in enumerate(itos)}

    counts = np.zeros((len(itos), len(itos)), dtype=np.int64)

    for word in words:
        wrapped = '.' + word + '.'
        for a, b in zip(wrapped, wrapped[1:]):
            counts[stoi[a], stoi[b]] += 1

    return counts, itos
