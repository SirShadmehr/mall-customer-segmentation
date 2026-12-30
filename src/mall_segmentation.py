"""Model utilities for the Mall Customer Segmentation dashboard."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]

def validate_data(data):
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    clean = data.copy()
    for col in FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    if clean[FEATURES].isna().any().any() or not np.isfinite(clean[FEATURES].to_numpy(float)).all():
        raise ValueError("Clustering features must be numeric, finite, and non-missing.")
    if len(clean) < 3:
        raise ValueError("At least three rows are required.")
    return clean

def compare_cluster_counts(data, k_values=range(2, 11)):
    clean = validate_data(data)
    scaled = StandardScaler().fit_transform(clean[FEATURES])
    rows = []
    for k in k_values:
        if 2 <= int(k) < len(clean):
            model = KMeans(n_clusters=int(k), random_state=42, n_init=20)
            labels = model.fit_predict(scaled)
            rows.append({"k": int(k), "inertia": float(model.inertia_),
                         "silhouette": float(silhouette_score(scaled, labels))})
    if not rows:
        raise ValueError("No valid cluster counts for this dataset.")
    return pd.DataFrame(rows)

def fit_segmentation(data, n_clusters=5):
    clean = validate_data(data)
    if not 2 <= int(n_clusters) < len(clean):
        raise ValueError("Cluster count must be at least 2 and smaller than row count.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean[FEATURES])
    model = KMeans(n_clusters=int(n_clusters), random_state=42, n_init=20)
    labels = model.fit_predict(scaled)
    assigned = clean.copy()
    assigned["Cluster"] = labels
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    centers.index.name = "Cluster"
    summary = assigned.groupby("Cluster").agg(
        customers=("Cluster", "size"),
        average_income=(FEATURES[0], "mean"),
        average_spending=(FEATURES[1], "mean"),
    ).round(2)
    summary["segment"] = [
        ("High" if centers.loc[i, FEATURES[0]] >= clean[FEATURES[0]].median() else "Low")
        + " income / "
        + ("High" if centers.loc[i, FEATURES[1]] >= clean[FEATURES[1]].median() else "Low")
        + " spending" for i in summary.index
    ]
    return {"assignments": assigned, "centers": centers, "summary": summary,
            "metrics": {"n_samples": len(clean), "n_clusters": int(n_clusters),
                        "silhouette": float(silhouette_score(scaled, labels))}}
