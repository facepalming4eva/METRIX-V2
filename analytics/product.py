from __future__ import annotations

import numpy as np
import pandas as pd


def abc_xyz_classification(
    sales: pd.DataFrame,
    sku_col: str = "Product",
    date_col: str = "Date",
    quantity_col: str = "Quantity",
    revenue_col: str = "Revenue",
    x_cv_max: float = 0.50,
    y_cv_max: float = 1.00,
    min_months: int = 3,
) -> pd.DataFrame:
    """ABC by cumulative revenue; XYZ CV measured only first-to-last sale month."""
    required = {sku_col, date_col, quantity_col, revenue_col}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(f"Missing columns for ABC-XYZ: {', '.join(sorted(missing))}")
    work = sales[[sku_col, date_col, quantity_col, revenue_col]].copy()
    work[sku_col] = work[sku_col].astype("string").str.strip()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[quantity_col] = pd.to_numeric(work[quantity_col], errors="coerce")
    work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
    work = work.dropna(subset=[sku_col, date_col, quantity_col, revenue_col])
    work = work[work[sku_col].ne("") & work[sku_col].str.casefold().ne("unspecified")]
    if work.empty:
        return pd.DataFrame(columns=[sku_col, "Revenue", "Revenue_Share_%", "Cumulative_Revenue_Share_%", "ABC_Class", "Demand_CV", "XYZ_Class", "ABC_XYZ"])

    portfolio = work.groupby(sku_col).agg(Revenue=(revenue_col, "sum"), Units=(quantity_col, "sum"))
    portfolio = portfolio.sort_values("Revenue", ascending=False)
    total = float(portfolio["Revenue"].sum())
    portfolio["Revenue_Share_%"] = portfolio["Revenue"] / total * 100 if total else 0.0
    portfolio["Cumulative_Revenue_Share_%"] = portfolio["Revenue_Share_%"].cumsum()
    cumulative_before = portfolio["Cumulative_Revenue_Share_%"] - portfolio["Revenue_Share_%"]
    portfolio["ABC_Class"] = np.select(
        [cumulative_before < 80, cumulative_before < 95], ["A", "B"], default="C"
    )

    work["Month"] = work[date_col].dt.to_period("M").dt.to_timestamp()
    xyz = {}
    for sku, group in work.groupby(sku_col):
        monthly = group.groupby("Month")[quantity_col].sum().sort_index()
        full_months = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
        demand = monthly.reindex(full_months, fill_value=0.0).astype(float)
        if len(demand) < min_months or demand.mean() <= 0:
            cv, xyz_class = np.nan, "Insufficient history"
        else:
            cv = float(demand.std(ddof=0) / demand.mean())
            xyz_class = "X" if cv <= x_cv_max else "Y" if cv <= y_cv_max else "Z"
        xyz[sku] = {"Demand_CV": cv, "XYZ_Class": xyz_class, "Active_Months": len(demand)}
    xyz_df = pd.DataFrame.from_dict(xyz, orient="index").rename_axis(sku_col)
    result = portfolio.join(xyz_df).reset_index()
    result["ABC_XYZ"] = result["ABC_Class"] + "-" + result["XYZ_Class"].replace({"Insufficient history": "Insufficient"})
    return result
