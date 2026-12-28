import numpy as np
import pandas as pd


def revenue_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Regions down, quarters across, each cell the sum of `revenue` (0 when
    there is no row). Both axes sorted ascending.
    """
    table = pd.pivot_table(
        df,
        index="region",
        columns="quarter",
        values="revenue",
        aggfunc="sum",
        fill_value=0,
        sort=True,
    )
    return table


def add_totals(grid: pd.DataFrame) -> pd.DataFrame:
    """
    A new grid with a "Total" row (column sums) and a "Total" column (row sums),
    including the grand total in the corner. The input is not changed.
    """
    out = grid.copy()
    out["Total"] = out.sum(axis=1)
    out.loc["Total"] = out.sum(axis=0)
    return out


def count_table(df: pd.DataFrame, row: str, col: str) -> pd.DataFrame:
    """Counts of rows for every pair of values of `row` (down) and `col` (across)."""
    return pd.crosstab(df[row], df[col])


def row_percentages(table: pd.DataFrame) -> pd.DataFrame:
    """Each cell as a percentage of its row total (rows sum to 100); zero rows -> NaN."""
    row_totals = table.sum(axis=1).replace(0, np.nan)
    return table.div(row_totals, axis=0) * 100.0


def to_long(wide: pd.DataFrame, id_col: str, var_name: str, value_name: str) -> pd.DataFrame:
    """
    Melt all columns except id_col. Columns: id_col, var_name, value_name.
    Ordered by id (original row order) then original column order; fresh index.
    """
    value_cols = [c for c in wide.columns if c != id_col]
    work = wide.copy()
    work["_row_order"] = np.arange(len(work))

    melted = work.melt(
        id_vars=[id_col, "_row_order"],
        value_vars=value_cols,
        var_name=var_name,
        value_name=value_name,
    )

    col_order = {c: i for i, c in enumerate(value_cols)}
    melted["_col_order"] = melted[var_name].map(col_order)

    out = (
        melted.sort_values(by=["_row_order", "_col_order"], kind="mergesort")
        .drop(columns=["_row_order", "_col_order"])
        .reset_index(drop=True)
    )
    return out
