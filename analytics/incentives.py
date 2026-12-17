from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SLABS = [
    {"label": "Slab 1", "min_sales": 2_000_000.0, "rate_pct": 1.0},
    {"label": "Slab 2", "min_sales": 4_000_000.0, "rate_pct": 1.5},
    {"label": "Slab 3", "min_sales": 6_000_000.0, "rate_pct": 2.0},
]


def calculate_incentives(
    frame: pd.DataFrame,
    group_col: str = "Customer",
    sales_col: str = "Revenue",
    invoice_col: str | None = "Invoice",
    slabs: list[dict] | None = None,
    min_invoices: int = 1,
    payout_basis: str = "all_sales",
) -> pd.DataFrame:
    """Apply one of three configurable rate slabs, excluding missing group IDs.

    payout_basis: 'all_sales' applies the selected rate to all qualifying sales;
                   'above_threshold' applies it only to sales above that slab floor.
    The function is a simulator, not an approved settlement calculator.
    """
    if group_col not in frame or sales_col not in frame:
        raise ValueError("The group and sales columns must exist in the input data")
    if payout_basis not in {"all_sales", "above_threshold"}:
        raise ValueError("payout_basis must be 'all_sales' or 'above_threshold'")
    if min_invoices < 0:
        raise ValueError("min_invoices cannot be negative")
    configured = sorted(slabs or DEFAULT_SLABS, key=lambda x: float(x["min_sales"]))
    if len(configured) != 3:
        raise ValueError("Exactly three slabs must be configured")
    floors = [float(s["min_sales"]) for s in configured]
    if len(set(floors)) != 3 or any(x < 0 for x in floors):
        raise ValueError("Slab thresholds must be unique and non-negative")
    if any(float(s["rate_pct"]) < 0 or float(s["rate_pct"]) > 100 for s in configured):
        raise ValueError("Slab rates must be between 0 and 100")

    work = frame.loc[frame[group_col].notna()].copy()
    work[group_col] = work[group_col].astype("string").str.strip()
    work = work[work[group_col].ne("") & work[group_col].str.casefold().ne("unspecified")]
    work[sales_col] = pd.to_numeric(work[sales_col], errors="coerce").fillna(0.0)
    agg = work.groupby(group_col, as_index=False).agg(Sales=(sales_col, "sum"))
    if invoice_col and invoice_col in work.columns:
        counts = work.groupby(group_col)[invoice_col].nunique(dropna=True)
        agg["Invoices"] = agg[group_col].map(counts).fillna(0).astype(int)
        invoice_count_available = True
    else:
        agg["Invoices"] = np.nan
        invoice_count_available = False

    def choose_slab(sales: float):
        eligible = [s for s in configured if sales >= float(s["min_sales"])]
        return max(eligible, key=lambda x: float(x["min_sales"])) if eligible else None

    results = []
    for row in agg.to_dict("records"):
        selected = choose_slab(float(row["Sales"]))
        invoice_gate = (not invoice_count_available and min_invoices == 0) or (
            invoice_count_available and int(row["Invoices"]) >= min_invoices
        )
        qualified = selected is not None and invoice_gate
        threshold = float(selected["min_sales"]) if selected else np.nan
        rate = float(selected["rate_pct"]) if selected else 0.0
        basis_amount = (
            float(row["Sales"]) if payout_basis == "all_sales"
            else max(0.0, float(row["Sales"]) - threshold) if selected else 0.0
        ) if qualified else 0.0
        results.append({
            group_col: row[group_col],
            "Sales": float(row["Sales"]),
            "Invoices": row["Invoices"],
            "Slab": selected["label"] if qualified else "Not qualified",
            "Threshold": threshold,
            "Rate_%": rate if qualified else 0.0,
            "Qualified": bool(qualified),
            "Payout_Basis": payout_basis,
            "Eligible_Sales": basis_amount,
            "Illustrative_Reward": basis_amount * rate / 100.0,
        })
    return pd.DataFrame(results).sort_values("Sales", ascending=False).reset_index(drop=True)
