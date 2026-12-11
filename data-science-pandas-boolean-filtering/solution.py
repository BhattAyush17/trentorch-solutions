import pandas as pd


def in_range(df: pd.DataFrame, column: str, low, high) -> pd.DataFrame:
    """Rows where low <= df[column] <= high. NaN rows are dropped."""
    mask = (df[column] >= low) & (df[column] <= high)
    return df.loc[mask]


def from_cities_and_old_enough(df: pd.DataFrame, cities, min_age) -> pd.DataFrame:
    """Rows whose city is in `cities` AND whose age >= min_age."""
    mask = df["city"].isin(cities) & (df["age"] >= min_age)
    return df.loc[mask]


def any_extreme(df: pd.DataFrame, column: str, low, high) -> pd.DataFrame:
    """Rows where column < low OR column > high. NaN is not extreme (dropped)."""
    mask = (df[column] < low) | (df[column] > high)
    return df.loc[mask]


def exclude_values(df: pd.DataFrame, column: str, values) -> pd.DataFrame:
    """Rows whose column is NOT in `values`. A NaN row is kept."""
    mask = ~df[column].isin(values)
    return df.loc[mask]


def complete_rows(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Rows with no missing value in any of the listed columns."""
    return df.dropna(subset=columns)
