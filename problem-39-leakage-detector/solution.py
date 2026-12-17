def solve(columns):
    # TODO: Return the columns whose lowercase name contains a leakage keyword.
    leakage_keywords = (
        "target",
        "label",
        "future",
        "outcome",
        "post_",
        "after_",
        "leak",
    )
    return [
        col for col in columns
        if any(kw in col.lower() for kw in leakage_keywords)
    ]
    pass
