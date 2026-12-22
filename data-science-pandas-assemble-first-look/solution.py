import pandas as pd


def profile(df: pd.DataFrame) -> dict:
    """
    A first look at `df` as a dict with the keys
      n_rows, n_cols, missing, n_duplicate_rows, numeric, categorical
    (see the Statement for what each one holds).
    """
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    missing = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    n_duplicate_rows = int(df.duplicated().sum()) if n_rows > 0 else 0

    numeric = {}
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        numeric[col] = {
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "median": float(s.median()),
            "max": float(s.max()),
        }

    categorical = {}
    for col in df.select_dtypes(exclude="number").columns:
        s = df[col].dropna()
        if s.empty:
            top, top_count = None, 0
        else:
            vc = s.value_counts()
            top_val, top_count = sorted(
                vc.items(), key=lambda x: (-int(x[1]), str(x[0]))
            )[0]
            top = top_val.item() if hasattr(top_val, "item") else top_val
            top_count = int(top_count)

        categorical[col] = {
            "n_unique": int(s.nunique()),
            "top": top,
            "top_count": top_count,
        }

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing": missing,
        "n_duplicate_rows": n_duplicate_rows,
        "numeric": numeric,
        "categorical": categorical,
    }
