import pandas as pd


def monthly_report(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """
    One row per month (month start, index named "month"), every month from the
    first to the last valid order. Columns: orders, revenue, avg_order_value,
    growth_pct, top_region. See the Statement for the exact rules.
    """
    columns = ["orders", "revenue", "avg_order_value", "growth_pct", "top_region"]

    def _empty_result() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "orders": pd.Series(dtype="int64"),
                "revenue": pd.Series(dtype="float64"),
                "avg_order_value": pd.Series(dtype="float64"),
                "growth_pct": pd.Series(dtype="float64"),
                "top_region": pd.Series(dtype="object"),
            },
            index=pd.DatetimeIndex([], name="month"),
        )

    if orders.empty or customers.empty:
        return _empty_result()

    
    df = orders.copy()
    df["order_date"] = pd.to_datetime(
        df["order_date"], format="%Y-%m-%d", errors="coerce"
    )
    df = df.dropna(subset=["order_date"])

    if df.empty:
        return _empty_result()


    df = df.merge(
        customers[["id", "region"]],
        left_on="customer_id",
        right_on="id",
        how="inner",
    )

    if df.empty:
        return _empty_result()

    
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

   
    all_months = pd.date_range(
        start=df["month"].min(),
        end=df["month"].max(),
        freq="MS",
        name="month",
    )

   
    monthly = df.groupby("month").agg(
        orders=("order_id", "count"),
        revenue=("amount", "sum"),
    )
    monthly = monthly.reindex(all_months, fill_value=0)
    monthly["orders"] = monthly["orders"].astype("int64")
    monthly["revenue"] = monthly["revenue"].astype("float64")

    
    monthly["avg_order_value"] = monthly["revenue"].where(
        monthly["orders"] > 0
    ) / monthly["orders"].where(monthly["orders"] > 0)

   
    prev_revenue = monthly["revenue"].shift(1)
    valid_prev = prev_revenue.where(prev_revenue != 0)
    monthly["growth_pct"] = 100.0 * (monthly["revenue"] - valid_prev) / valid_prev

    
    region_rev = (
        df.groupby(["month", "region"], as_index=False)["amount"]
        .sum()
        .sort_values(
            by=["month", "amount", "region"],
            ascending=[True, False, True],
        )
        .drop_duplicates(subset=["month"], keep="first")
        .set_index("month")["region"]
    )
    monthly["top_region"] = region_rev.reindex(all_months)

    return monthly[columns]
