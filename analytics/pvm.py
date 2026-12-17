from __future__ import annotations

import numpy as np
import pandas as pd


def price_volume_mix(
    previous: pd.DataFrame,
    current: pd.DataFrame,
    sku_col: str = "Product",
    quantity_col: str = "Quantity",
    revenue_col: str = "Revenue",
) -> dict:
    """Exact additive price-volume-mix bridge with separate new/discontinued SKU effects.

    Continuing SKUs are decomposed into:
      volume = change in total continuing-SKU units at the prior-period weighted ASP
      mix = SKU-level volume change at prior SKU prices less the total-volume effect
      price = current units multiplied by each SKU's price change

    New SKUs contribute their current revenue; discontinued SKUs contribute the
    negative of their prior revenue. The five effects reconcile to total revenue change.
    """
    required = {sku_col, quantity_col, revenue_col}
    for name, frame in (("previous", previous), ("current", current)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} data is missing columns: {', '.join(sorted(missing))}")

    def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
        work = frame[[sku_col, quantity_col, revenue_col]].copy()
        work[sku_col] = work[sku_col].astype("string").str.strip()
        work[quantity_col] = pd.to_numeric(work[quantity_col], errors="coerce")
        work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
        work = work.dropna(subset=[sku_col, quantity_col, revenue_col])
        work = work[work[sku_col].ne("")]
        out = work.groupby(sku_col, as_index=True).agg(
            Quantity=(quantity_col, "sum"), Revenue=(revenue_col, "sum")
        )
        out["Price"] = out["Revenue"] / out["Quantity"].replace(0, np.nan)
        return out

    prior = aggregate(previous)
    now = aggregate(current)
    prior_skus, current_skus = set(prior.index), set(now.index)
    continuing = sorted(prior_skus & current_skus)
    new_skus = sorted(current_skus - prior_skus)
    discontinued_skus = sorted(prior_skus - current_skus)

    prior_cont = prior.loc[continuing] if continuing else prior.iloc[0:0]
    current_cont = now.loc[continuing] if continuing else now.iloc[0:0]
    base_qty = float(prior_cont["Quantity"].sum())
    current_qty = float(current_cont["Quantity"].sum())
    base_revenue = float(prior_cont["Revenue"].sum())
    current_cont_revenue = float(current_cont["Revenue"].sum())
    base_weighted_price = base_revenue / base_qty if base_qty else 0.0

    volume_effect = (current_qty - base_qty) * base_weighted_price
    sku_volume_at_base_price = float(
        ((current_cont["Quantity"] - prior_cont["Quantity"]) * prior_cont["Price"]).sum()
    ) if continuing else 0.0
    mix_effect = sku_volume_at_base_price - volume_effect
    price_effect = float(
        (current_cont["Quantity"] * (current_cont["Price"] - prior_cont["Price"])).sum()
    ) if continuing else 0.0
    new_effect = float(now.loc[new_skus, "Revenue"].sum()) if new_skus else 0.0
    discontinued_effect = -float(prior.loc[discontinued_skus, "Revenue"].sum()) if discontinued_skus else 0.0

    prior_total = float(prior["Revenue"].sum())
    current_total = float(now["Revenue"].sum())
    observed_change = current_total - prior_total
    explained_change = volume_effect + mix_effect + price_effect + new_effect + discontinued_effect
    difference = observed_change - explained_change

    detail = pd.DataFrame({
        sku_col: sorted(prior_skus | current_skus),
    })
    if not detail.empty:
        detail = detail.set_index(sku_col)
        detail["Prior_Quantity"] = prior["Quantity"]
        detail["Current_Quantity"] = now["Quantity"]
        detail["Prior_Revenue"] = prior["Revenue"]
        detail["Current_Revenue"] = now["Revenue"]
        detail = detail.fillna(0).reset_index()
        detail["SKU_Status"] = np.select(
            [detail[sku_col].isin(new_skus), detail[sku_col].isin(discontinued_skus)],
            ["New", "Discontinued"], default="Continuing"
        )

    effects = pd.DataFrame([
        {"Effect": "Volume (continuing SKUs)", "Impact": volume_effect},
        {"Effect": "Mix (continuing SKUs)", "Impact": mix_effect},
        {"Effect": "Price (continuing SKUs)", "Impact": price_effect},
        {"Effect": "New SKUs", "Impact": new_effect},
        {"Effect": "Discontinued SKUs", "Impact": discontinued_effect},
    ])
    return {
        "prior_revenue": prior_total,
        "current_revenue": current_total,
        "observed_change": observed_change,
        "explained_change": explained_change,
        "difference": difference,
        "effects": effects,
        "sku_detail": detail,
        "continuing_sku_count": len(continuing),
        "new_sku_count": len(new_skus),
        "discontinued_sku_count": len(discontinued_skus),
    }
