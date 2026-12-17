from __future__ import annotations

import numpy as np
import pandas as pd


def exact_duplicate_mask(frame: pd.DataFrame, ignore_columns: tuple[str, ...] = ("_Source_Sheet",)) -> pd.Series:
    """Mark exact duplicate records, ignoring worksheet provenance metadata."""
    compare = frame.drop(columns=list(ignore_columns), errors="ignore")
    return compare.duplicated(keep="first")


def crossfoot_checks(
    total_revenue: float,
    monthly_revenue: float,
    identified_customer_revenue: float,
    unidentified_customer_revenue: float,
    identified_product_revenue: float,
    unidentified_product_revenue: float,
    external_control_total: float | None = None,
    tolerance: float = 0.01,
) -> pd.DataFrame:
    """Independent aggregation cross-foots plus optional external control total."""
    checks = [
        ("Monthly total vs sales total", total_revenue, monthly_revenue),
        ("Customer identified + unidentified vs sales total", total_revenue, identified_customer_revenue + unidentified_customer_revenue),
        ("Product identified + unidentified vs sales total", total_revenue, identified_product_revenue + unidentified_product_revenue),
    ]
    if external_control_total is not None and np.isfinite(external_control_total):
        checks.append(("External control total vs sales total", float(external_control_total), total_revenue))
    rows = []
    for name, expected, actual in checks:
        difference = float(actual - expected)
        rows.append({"Check": name, "Expected": float(expected), "Calculated": float(actual), "Difference": difference, "Passed": bool(np.isclose(expected, actual, atol=tolerance, rtol=1e-9))})
    return pd.DataFrame(rows)
