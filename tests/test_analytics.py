import numpy as np
import pandas as pd

from analytics.customer import rfm_analysis, kmeans_customer_segments
from analytics.forecasting import rolling_origin_backtest
from analytics.incentives import calculate_incentives
from analytics.product import abc_xyz_classification
from analytics.pvm import price_volume_mix
from analytics.quality import exact_duplicate_mask, crossfoot_checks
from analytics.sql_store import sqlite_snapshot_bytes, sql_analytics_tables
import sqlite3


def test_price_volume_mix_reconciles_and_separates_new_discontinued_skus():
    prior = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Quantity": [100, 50, 10],
        "Revenue": [1000, 1000, 200],
    })
    current = pd.DataFrame({
        "Product": ["A", "B", "D"],
        "Quantity": [120, 30, 20],
        "Revenue": [1320, 720, 500],
    })
    result = price_volume_mix(prior, current)
    assert np.isclose(result["observed_change"], 340.0)
    assert result["new_sku_count"] == 1
    assert result["discontinued_sku_count"] == 1
    assert np.isclose(result["effects"]["Impact"].sum(), 340.0)
    assert np.isclose(result["difference"], 0.0, atol=1e-8)
    effects = result["effects"].set_index("Effect")["Impact"]
    assert np.isclose(effects["New SKUs"], 500.0)
    assert np.isclose(effects["Discontinued SKUs"], -200.0)


def test_price_volume_mix_handles_missing_sku_column():
    try:
        price_volume_mix(pd.DataFrame({"Quantity": [1], "Revenue": [2]}), pd.DataFrame({"Quantity": [1], "Revenue": [3]}))
    except ValueError as exc:
        assert "Product" in str(exc)
    else:
        raise AssertionError("Expected a clear input validation error")


def test_rolling_origin_backtest_has_comparable_folds_and_wape():
    idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    values = np.arange(1, 25, dtype=float) * 100
    monthly = pd.DataFrame({"Month": idx, "Revenue": values})
    result = rolling_origin_backtest(monthly, horizon=1, min_train=6, max_folds=5)
    assert result["folds"] == 5
    model_metrics = result["metrics"]
    assert set(model_metrics["Model"]) == {"Naive", "Linear trend", "Seasonal naive"}
    assert model_metrics["Folds"].nunique() == 1
    linear = model_metrics.loc[model_metrics["Model"] == "Linear trend", "WAPE_%"].iloc[0]
    assert linear < 1.0
    seasonal_future = result["future_forecasts"].query("Model == 'Seasonal naive'")
    assert np.isclose(seasonal_future.iloc[0]["Forecast"], values[12])


def test_forecast_rejects_too_short_series():
    with np.testing.assert_raises(ValueError):
        rolling_origin_backtest(pd.Series([10, 20, 30]), min_train=6)


def test_three_slab_incentive_gates_and_unspecified_exclusion():
    data = pd.DataFrame({
        "Customer": ["A", "A", "B", "Unspecified"],
        "Invoice": ["I1", "I2", "I3", "I4"],
        "Revenue": [125, 125, 350, 9000],
    })
    slabs = [
        {"label": "S1", "min_sales": 100, "rate_pct": 1},
        {"label": "S2", "min_sales": 200, "rate_pct": 2},
        {"label": "S3", "min_sales": 300, "rate_pct": 3},
    ]
    result = calculate_incentives(data, slabs=slabs, min_invoices=2, payout_basis="all_sales")
    assert set(result["Customer"]) == {"A", "B"}
    a = result.set_index("Customer").loc["A"]
    b = result.set_index("Customer").loc["B"]
    assert a["Slab"] == "S2"
    assert np.isclose(a["Illustrative_Reward"], 5.0)
    assert not bool(b["Qualified"])
    assert np.isclose(result["Illustrative_Reward"].sum(), 5.0)


def test_incentive_above_threshold_basis():
    data = pd.DataFrame({"Customer": ["A", "A"], "Invoice": ["1", "2"], "Revenue": [120, 100]})
    slabs = [
        {"label": "S1", "min_sales": 100, "rate_pct": 1},
        {"label": "S2", "min_sales": 200, "rate_pct": 2},
        {"label": "S3", "min_sales": 300, "rate_pct": 3},
    ]
    result = calculate_incentives(data, slabs=slabs, min_invoices=2, payout_basis="above_threshold")
    assert np.isclose(result.iloc[0]["Eligible_Sales"], 20)
    assert np.isclose(result.iloc[0]["Illustrative_Reward"], 0.4)


def test_abc_xyz_variability_ignores_prelaunch_and_postdiscontinuation_zeros():
    data = pd.DataFrame({
        "Product": ["X", "X", "X", "Y", "Y", "Y"],
        "Date": pd.to_datetime(["2023-02-10", "2023-03-10", "2023-04-10", "2023-02-10", "2023-03-10", "2023-04-10"]),
        "Quantity": [10, 10, 10, 10, 0, 30],
        "Revenue": [100, 100, 100, 100, 0, 300],
    })
    result = abc_xyz_classification(data).set_index("Product")
    assert result.loc["X", "XYZ_Class"] == "X"
    assert result.loc["X", "Demand_CV"] == 0
    assert result.loc["Y", "XYZ_Class"] == "Y"


def test_rfm_excludes_unspecified_and_kmeans_runs_deterministically():
    rows = []
    for i in range(8):
        for month in range(1, 4 + (i % 3)):
            rows.append({
                "Customer": f"C{i}",
                "Date": pd.Timestamp(2024, month, min(5 + i, 25)),
                "Invoice": f"I{i}-{month}",
                "Revenue": float((i + 1) * (month + 2) * 100),
            })
    rows.append({"Customer": "Unspecified", "Date": pd.Timestamp("2024-05-01"), "Invoice": "MISS", "Revenue": 1e9})
    rfm = rfm_analysis(pd.DataFrame(rows))
    assert len(rfm) == 8
    assert "Unspecified" not in set(rfm["Customer"])
    result = kmeans_customer_segments(rfm)
    assert result["selected_k"] in {2, 3, 4, 5}
    assert result["customers"]["Cluster"].notna().all()


def test_crossfoot_can_fail_against_external_control_total():
    checks = crossfoot_checks(100.0, 100.0, 80.0, 20.0, 90.0, 10.0, external_control_total=125.0)
    assert checks["Passed"].tolist() == [True, True, True, False]


def test_duplicate_detection_ignores_sheet_provenance():
    frame = pd.DataFrame({"Invoice": ["I1", "I1", "I2"], "Amount": [100, 100, 200], "_Source_Sheet": ["A", "B", "B"]})
    mask = exact_duplicate_mask(frame)
    assert mask.tolist() == [False, True, False]


def test_sqlite_snapshot_contains_exported_tables():
    payload = sqlite_snapshot_bytes({"sales": pd.DataFrame({"Revenue": [10.0, 20.0]}), "customers": pd.DataFrame({"Customer": ["A"]})})
    connection = sqlite3.connect(":memory:")
    connection.deserialize(payload)
    count = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    assert count == 2
    connection.close()


def test_sql_analytics_runs_monthly_customer_product_groupbys():
    sales = pd.DataFrame({
        "Date": pd.to_datetime(["2024-01-03", "2024-01-18", "2024-02-02", "2024-02-09"]),
        "Customer": ["A", "A", "B", "Unspecified"],
        "Product": ["X", "Y", "X", "X"],
        "Quantity": [2, 3, 4, 100],
        "Revenue": [20, 45, 40, 999],
    })
    result = sql_analytics_tables(sales)
    assert len(result["monthly"]) == 2
    assert np.isclose(result["monthly"]["Revenue"].sum(), 1104)
    assert set(result["customers"]["Customer"]) == {"A", "B"}
    assert "Unspecified" not in set(result["customers"]["Customer"])
    assert set(result["products"]["Product"]) == {"X", "Y"}
    assert np.isclose(result["products"]["Revenue"].sum(), 1104)
