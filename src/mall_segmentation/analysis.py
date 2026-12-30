"""Analysis helpers for the Mall Customer Segmentation dashboard."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]

def prepare_data(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    clean = frame.copy()
    clean[FEATURES] = clean[FEATURES].apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(subset=FEATURES).reset_index(drop=True)
    if len(clean) < 3 or not np.isfinite(clean[FEATURES].to_numpy()).all():
        raise ValueError("At least 3 rows with finite income and spending values are required.")
    return clean

def cluster_customers(frame: pd.DataFrame, n_clusters: int = 5, random_state: int = 42):
    clean = prepare_data(frame)
    if not 2 <= int(n_clusters) < len(clean):
        raise ValueError("Cluster count must be between 2 and number of customers minus 1.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean[FEATURES])
    model = KMeans(n_clusters=int(n_clusters), random_state=random_state, n_init=20)
    labels = model.fit_predict(scaled)
    clean["Cluster"] = labels
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    summary = clean.groupby("Cluster").agg(
        customer_count=("Cluster", "size"),
        mean_income=(FEATURES[0], "mean"),
        mean_spending=(FEATURES[1], "mean"),
    ).round(2).reset_index()
    score = float(silhouette_score(scaled, labels))
    return clean, summary, centers, score, scaler, model

def describe_segment(row, income_median: float, spending_median: float) -> str:
    income = "higher income" if row["mean_income"] >= income_median else "lower income"
    spending = "higher spending" if row["mean_spending"] >= spending_median else "lower spending"
    return f"{income}, {spending}"
