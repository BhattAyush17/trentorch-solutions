import numpy as np
import pandas as pd


def group_summary(df: pd.DataFrame, key: str, value: str) -> pd.DataFrame:
    """
    One row per distinct key (sorted ascending), columns n, mean, median, max
    of `value` (missing ignored; n counts the known values).
    """
    summary = (
        df.groupby(key, sort=True, dropna=True)[value]
        .agg(
            n="count",
            mean="mean",
            median="median",
            max="max",
        )
    )
    summary["n"] = summary["n"].astype(int)
    return summary


def add_group_mean(df: pd.DataFrame, key: str, value: str) -> pd.DataFrame:
    """A copy of df plus the column "<value>_group_mean" (mean over the row's group)."""
    out = df.copy()
    out[f"{value}_group_mean"] = df.groupby(key, dropna=True)[value].transform("mean")
    return out


def zscore_within_group(df: pd.DataFrame, key: str, value: str) -> pd.Series:
    """
    (value - group mean) / group sample std, float Series with df's index.
    NaN for a missing value, a group of one, std 0, or a missing key.
    """
    val = df[value].astype(float)
    grp = df.groupby(key, dropna=True)[value]

    mean = grp.transform("mean").astype(float)
    std = grp.transform("std", ddof=1).astype(float)
    count = grp.transform("count")

    valid = (
        df[key].notna()
        & val.notna()
        & (count > 1)
        & std.notna()
        & (std > 0.0)
    )

    result = pd.Series(np.nan, index=df.index, dtype=float)
    result.loc[valid] = (val.loc[valid] - mean.loc[valid]) / std.loc[valid]
    return result


def top_n_per_group(df: pd.DataFrame, key: str, value: str, n: int) -> pd.DataFrame:
    """
    The n largest-`value` rows of each key (ties keep input order), ordered by
    key ascending then value descending. All columns, original index labels.
    """
    if n <= 0 or df.empty:
        return df.iloc[0:0].copy()

    work = df.copy()
    work["_pos"] = np.arange(len(work))
    work = work[work[key].notna() & work[value].notna()]

    ordered = work.sort_values(
        by=[key, value, "_pos"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    mask = ordered.groupby(key, sort=False).cumcount() < n
    return ordered.loc[mask].drop(columns=["_pos"])
