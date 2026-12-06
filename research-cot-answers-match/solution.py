def answers_match(pred, gold):
    """
    pred: the extracted predicted answer
    gold: the reference answer

    Returns:
        True if the answers are equal after removing commas and case, or if they are
        numbers with the same value. Otherwise False.
    """
    # TODO: Normalize both answers, compare as numbers when possible, otherwise as strings (see Theory).
    if pred is None or gold is None:
        return False

    pred = pred.replace(",", "").strip().lower()
    gold = gold.replace(",", "").strip().lower()

    try:
        return float(pred) == float(gold)
    except ValueError:
        return pred == gold
    pass
