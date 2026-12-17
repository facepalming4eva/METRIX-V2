from __future__ import annotations

import numpy as np
import pandas as pd


def _linear_forecast(values: np.ndarray, horizon: int) -> np.ndarray:
    x = np.arange(len(values), dtype=float)
    if len(values) == 1:
        return np.repeat(float(values[-1]), horizon)
    slope, intercept = np.polyfit(x, values.astype(float), 1)
    future_x = np.arange(len(values), len(values) + horizon, dtype=float)
    return np.maximum(0.0, intercept + slope * future_x)


def rolling_origin_backtest(
    monthly: pd.Series | pd.DataFrame,
    value_col: str = "Revenue",
    horizon: int = 1,
    min_train: int = 6,
    max_folds: int = 6,
    seasonal_period: int = 12,
) -> dict:
    """Expanding-window rolling-origin backtest for naive, linear and seasonal-naive.

    WAPE is calculated across all out-of-sample predictions per model. Seasonal
    naive is only evaluated when each fold has at least `seasonal_period` history.
    """
    if horizon < 1 or max_folds < 1 or min_train < 2:
        raise ValueError("horizon/max_folds must be positive and min_train must be at least 2")
    if isinstance(monthly, pd.DataFrame):
        if value_col not in monthly.columns:
            raise ValueError(f"Missing forecast value column: {value_col}")
        if "Month" in monthly.columns:
            series = pd.Series(monthly[value_col].to_numpy(), index=pd.to_datetime(monthly["Month"]))
        else:
            series = pd.Series(monthly[value_col].to_numpy())
    else:
        series = monthly.copy()
    series = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if isinstance(series.index, pd.DatetimeIndex):
        series = series.sort_index()
        full_index = pd.date_range(series.index.min(), series.index.max(), freq="MS")
        series = series.reindex(full_index, fill_value=0.0)
    values = series.to_numpy(dtype=float)
    if len(values) < min_train + horizon:
        raise ValueError(f"Need at least {min_train + horizon} monthly observations; found {len(values)}")

    effective_min_train = max(min_train, seasonal_period) if len(values) >= seasonal_period + horizon else min_train
    origins = list(range(effective_min_train, len(values) - horizon + 1))[-max_folds:]
    records: list[dict] = []
    for fold_number, origin in enumerate(origins, start=1):
        train = values[:origin]
        actual = values[origin:origin + horizon]
        predictions = {
            "Naive": np.repeat(train[-1], horizon),
            "Linear trend": _linear_forecast(train, horizon),
        }
        if len(train) >= seasonal_period:
            predictions["Seasonal naive"] = np.asarray(
                [train[(origin + step) - seasonal_period] for step in range(horizon)], dtype=float
            )
        for model, forecast in predictions.items():
            for step, (prediction, observed) in enumerate(zip(forecast, actual), start=1):
                target_idx = origin + step - 1
                target_period = series.index[target_idx] if isinstance(series.index, pd.DatetimeIndex) else target_idx
                records.append({
                    "Fold": fold_number,
                    "Origin": origin,
                    "Horizon_Step": step,
                    "Period": target_period,
                    "Model": model,
                    "Actual": float(observed),
                    "Forecast": float(prediction),
                    "Absolute_Error": abs(float(observed) - float(prediction)),
                })
    backtest = pd.DataFrame(records)
    metrics = []
    for model, group in backtest.groupby("Model"):
        denominator = float(group["Actual"].abs().sum())
        wape = float(group["Absolute_Error"].sum() / denominator * 100) if denominator else np.nan
        metrics.append({"Model": model, "WAPE_%": wape, "Predictions": len(group), "Folds": group["Fold"].nunique()})
    metrics_df = pd.DataFrame(metrics).sort_values("WAPE_%", na_position="last").reset_index(drop=True)

    latest = values
    future = {
        "Naive": np.repeat(latest[-1], horizon),
        "Linear trend": _linear_forecast(latest, horizon),
    }
    if len(latest) >= seasonal_period:
        future["Seasonal naive"] = np.asarray(
            [latest[len(latest) + step - seasonal_period] for step in range(horizon)], dtype=float
        )
    future_records = []
    for model, forecast in future.items():
        for step, prediction in enumerate(forecast, start=1):
            future_records.append({"Model": model, "Horizon_Step": step, "Forecast": float(prediction)})
    return {
        "backtest": backtest,
        "metrics": metrics_df,
        "future_forecasts": pd.DataFrame(future_records),
        "folds": len(origins),
        "horizon": horizon,
    }
