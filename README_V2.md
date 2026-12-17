# METRIX V2 — GitHub deployment package

This package preserves the existing Streamlit interface and adds separately testable analytical functions under `analytics/`.

## Analytical components

- `analytics/pvm.py`: exact additive price-volume-mix bridge for continuing SKUs, plus separate new and discontinued SKU effects.
- `analytics/forecasting.py`: expanding-window rolling-origin backtesting of naive, linear-trend and seasonal-naive baselines; WAPE reported on held-out predictions.
- `analytics/incentives.py`: configurable three-slab incentive simulator with minimum invoice gate, payout basis and missing-account exclusion.
- `analytics/customer.py`: RFM scores and log-scaled K-Means with silhouette-based selection of k.
- `analytics/product.py`: ABC-XYZ, with demand variability computed only between first and last observed sale month.
- `analytics/quality.py`: exact duplicate detection and independent aggregation cross-foot checks, including an optional external control total.
- `analytics/sql_store.py`: SQLite snapshot export.

## Tests

Run locally or in GitHub Actions with:

```bash
pytest -q
```

The unit tests cover PVM reconciliation and new/discontinued SKU treatment, rolling-origin forecasts and WAPE, slab selection and exclusion of `Unspecified`, XYZ demand windows, RFM/K-Means, cross-foot failure, duplicate detection and SQLite export.

## GitHub browser upload

Extract the ZIP in Windows File Explorer (no VS Code or Python installation required). In the GitHub repository choose **Add file → Upload files**, then upload:

- `app.py`
- `requirements.txt`
- the complete `analytics/` folder
- the complete `tests/` folder
- `.github/workflows/tests.yml`
- `README_V2.md` (optional; rename to `README.md` only after reviewing the existing README)

Commit all files together so Streamlit never sees an `app.py` that imports modules not yet uploaded.

## Important limitations

- PVM is an exact accounting decomposition, not causal attribution.
- Forecast baselines are not guarantees or confidence intervals. Seasonal naive requires sufficient history.
- K-Means segments are exploratory; labels do not predict churn or profitability.
- ABC is based on revenue, not margin. XYZ is based on quantity variability over the SKU's observed active span.
- The incentive simulator is not an official payout engine. It must be reconciled against the approved scheme and independently checked before any commercial settlement.
- Duplicate detection is exact-row detection. Identical rows can be legitimate in some source systems; review the exception log before assuming they are erroneous.
- A month is considered complete only through the user-confirmed source coverage date. The last transaction date alone cannot prove completeness.
- Never upload confidential RAK data to the public Streamlit application or public repository.
