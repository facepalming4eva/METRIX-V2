from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd

from analytics.customer import rfm_analysis, kmeans_customer_segments
from analytics.forecasting import rolling_origin_backtest
from analytics.incentives import calculate_incentives, DEFAULT_SLABS
from analytics.product import abc_xyz_classification
from analytics.pvm import price_volume_mix
from analytics.quality import exact_duplicate_mask, crossfoot_checks
from analytics.sql_store import sqlite_snapshot_bytes


def _load_app_functions():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    needed = {"parse_numeric", "safe_identifier", "clean_label", "safe_count", "analyze_data", "build_report"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in needed:
            node.decorator_list = []
            nodes.append(node)
    ns = {
        "np": np, "pd": pd, "re": re, "datetime": datetime,
        "price_volume_mix": price_volume_mix,
        "rolling_origin_backtest": rolling_origin_backtest,
        "calculate_incentives": calculate_incentives, "DEFAULT_SLABS": DEFAULT_SLABS,
        "rfm_analysis": rfm_analysis, "kmeans_customer_segments": kmeans_customer_segments,
        "abc_xyz_classification": abc_xyz_classification,
        "sqlite_snapshot_bytes": sqlite_snapshot_bytes,
        "exact_duplicate_mask": exact_duplicate_mask, "crossfoot_checks": crossfoot_checks,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(app_path), "exec"), ns)
    return ns


def _sample_sales():
    rows = []
    invoice = 1
    for month in pd.date_range("2023-01-01", "2024-06-01", freq="MS"):
        for customer, product, quantity, price in [("C1", "SKU-A", 10, 100), ("C2", "SKU-B", 5, 200)]:
            rows.append({
                "Date": month + pd.Timedelta(days=4),
                "Revenue": quantity * price,
                "Quantity": quantity,
                "Customer": customer,
                "Product": product,
                "Invoice": f"INV-{invoice}",
                "Channel": "Distributor",
                "Region": "West",
                "_Source_Sheet": "Sheet1",
            })
            invoice += 1
    duplicate = rows[4].copy()
    duplicate["_Source_Sheet"] = "Sheet2"
    rows.append(duplicate)
    rows.append({
        "Date": pd.Timestamp("2024-06-10"), "Revenue": 500, "Quantity": 5,
        "Customer": "C1", "Product": "SKU-A", "Invoice": "CN-9",
        "Channel": "Distributor", "Region": "West", "_Source_Sheet": "Sheet1",
    })
    return pd.DataFrame(rows)


def _mapping(include_invoice=True):
    return {
        "date": "Date", "revenue_mode": "field", "revenue": "Revenue",
        "quantity": "Quantity", "price": None, "customer": "Customer",
        "product": "Product", "invoice": "Invoice" if include_invoice else None,
        "channel": "Channel", "category": None, "region": "Region",
    }


def test_app_analysis_custom_prefix_duplicates_yoy_and_pvm():
    ns = _load_app_functions()
    result = ns["analyze_data"](
        _sample_sales(), _mapping(True), False, 90, 180, (), "CN",
        "same_period_last_year", "2024-06-30", None,
    )
    assert result["quality"]["duplicate_rows"] == 1
    assert result["quality"]["exception_counts"]["Cancellation invoice"] == 1
    assert result["has_comparison"]
    assert result["comparison_mode"] == "same_period_last_year"
    assert result["pvm"] is not None
    assert np.isclose(result["pvm"]["difference"], 0.0, atol=1e-8)
    # A real external control total mismatch must fail the cross-foot suite.
    failed = ns["analyze_data"](
        _sample_sales(), _mapping(True), False, 90, 180, (), "CN",
        "same_period_last_year", "2024-06-30", 1.0,
    )
    assert not failed["quality"]["reconciliation_pass"]


def test_build_report_handles_missing_invoice_counts_and_float_ids():
    ns = _load_app_functions()
    raw = _sample_sales()
    raw["Customer"] = raw["Customer"].map({"C1": 13085.0, "C2": 12415.0})
    result = ns["analyze_data"](
        raw, _mapping(False), False, 90, 180, (), "CN",
        "previous_3m", "2024-06-30", None,
    )
    report = ns["build_report"](result, "synthetic.csv", "£")
    assert "Invoices: Not mapped" in report
    assert "13085" in result["customers"]["Customer"].tolist()
    assert "13085.0" not in result["customers"]["Customer"].tolist()
    assert "nan invoices" not in report.lower()
