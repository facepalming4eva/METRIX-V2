from __future__ import annotations

import numpy as np
import pandas as pd


def rfm_analysis(
    sales: pd.DataFrame,
    customer_col: str = "Customer",
    date_col: str = "Date",
    revenue_col: str = "Revenue",
    invoice_col: str | None = "Invoice",
) -> pd.DataFrame:
    """Return customer-level RFM metrics and transparent 1–5 quintile scores."""
    required = {customer_col, date_col, revenue_col}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(f"Missing columns for RFM: {', '.join(sorted(missing))}")
    work = sales.copy()
    work[customer_col] = work[customer_col].astype("string").str.strip()
    work = work[work[customer_col].notna() & work[customer_col].ne("") & work[customer_col].str.casefold().ne("unspecified")]
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
    work = work.dropna(subset=[date_col, revenue_col])
    if work.empty:
        return pd.DataFrame(columns=[customer_col, "Recency_Days", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Score"])
    as_of = work[date_col].max().normalize()
    grouped = work.groupby(customer_col).agg(
        Last_Purchase=(date_col, "max"), Monetary=(revenue_col, "sum")
    )
    if invoice_col and invoice_col in work.columns and work[invoice_col].notna().any():
        frequency = work.groupby(customer_col)[invoice_col].nunique(dropna=True)
    else:
        # Fallback is distinct purchase dates, explicitly a proxy for order frequency.
        frequency = work.groupby(customer_col)[date_col].apply(lambda x: x.dt.normalize().nunique())
    grouped["Frequency"] = frequency
    grouped["Recency_Days"] = (as_of - grouped["Last_Purchase"].dt.normalize()).dt.days
    grouped = grouped.reset_index()

    # Rank-based quintiles handle small samples and duplicated values deterministically.
    grouped["R_Score"] = np.ceil((1 - grouped["Recency_Days"].rank(method="average", pct=True)) * 5).clip(1, 5).astype(int)
    grouped["F_Score"] = np.ceil(grouped["Frequency"].rank(method="average", pct=True) * 5).clip(1, 5).astype(int)
    grouped["M_Score"] = np.ceil(grouped["Monetary"].rank(method="average", pct=True) * 5).clip(1, 5).astype(int)
    grouped["RFM_Score"] = grouped[["R_Score", "F_Score", "M_Score"]].astype(str).agg("".join, axis=1)
    return grouped.sort_values(["Monetary", "Frequency"], ascending=False).reset_index(drop=True)


def kmeans_customer_segments(
    rfm: pd.DataFrame,
    feature_cols: tuple[str, ...] = ("Recency_Days", "Frequency", "Monetary"),
    k_values: tuple[int, ...] = (2, 3, 4, 5),
    random_state: int = 42,
) -> dict:
    """Scale log1p RFM features, choose k by silhouette, and return cluster labels."""
    if not set(feature_cols).issubset(rfm.columns):
        raise ValueError("RFM input is missing one or more clustering features")
    result = rfm.copy()
    if len(result) < 6:
        result["Cluster"] = pd.Series(dtype="Int64")
        return {"customers": result, "selected_k": None, "silhouette": np.nan, "scores": pd.DataFrame()}
    values = result.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0)
    transformed = np.log1p(values.to_numpy(dtype=float))
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(transformed)
    unique_rows = np.unique(scaled, axis=0)
    valid_ks = [k for k in k_values if 2 <= k < min(len(result), len(unique_rows))]
    if not valid_ks:
        result["Cluster"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        return {"customers": result, "selected_k": None, "silhouette": np.nan, "scores": pd.DataFrame()}
    candidates = []
    models = {}
    for k in valid_ks:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(scaled, labels))
        candidates.append({"k": k, "Silhouette": score})
        models[k] = (model, labels)
    if not candidates:
        result["Cluster"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        return {"customers": result, "selected_k": None, "silhouette": np.nan, "scores": pd.DataFrame()}
    scores = pd.DataFrame(candidates).sort_values("Silhouette", ascending=False).reset_index(drop=True)
    selected_k = int(scores.iloc[0]["k"])
    model, labels = models[selected_k]
    result["Cluster"] = labels.astype(int)
    return {
        "customers": result,
        "selected_k": selected_k,
        "silhouette": float(scores.iloc[0]["Silhouette"]),
        "scores": scores,
    }
