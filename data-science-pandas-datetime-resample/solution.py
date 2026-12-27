import pandas as pd


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse 'YYYY-MM-DD' text to datetimes; anything invalid becomes NaT."""
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Columns year, month, dayofweek (Mon=0), is_weekend, with dates's index."""
    dt = dates.dt
    dayofweek = dt.dayofweek
    return pd.DataFrame(
        {
            "year": dt.year,
            "month": dt.month,
            "dayofweek": dayofweek,
            "is_weekend": dayofweek >= 5,
        },
        index=dates.index,
    )


def monthly_total(df: pd.DataFrame, date_col: str, value_col: str) -> pd.Series:
    """
    Sum of value_col per calendar month, indexed by month start, every month
    from first to last (empty months = 0), named value_col.
    """
    if df.empty:
        return pd.Series(dtype=df[value_col].dtype, name=value_col)

    totals = (
        df.set_index(date_col)[value_col]
        .resample("MS")
        .sum()
    )
    totals.name = value_col
    return totals


def rolling_average(s: pd.Series, window: int) -> pd.Series:
    """Mean of each value and the window-1 before it; first window-1 are NaN."""
    return s.rolling(window=window, min_periods=window).mean()


def days_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole days from start to end (integer Series, negative if end is earlier)."""
    return (end - start).dt.days
