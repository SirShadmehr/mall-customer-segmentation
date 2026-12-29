from pathlib import Path
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.mall_segmentation import fit_segmentation, compare_cluster_counts

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("Mall Customer Segmentation")
st.caption("Explore customer groups using annual income and spending score.")

uploaded = st.sidebar.file_uploader("Upload Mall_Customers.csv", type="csv")
default_path = Path("data/raw/Mall_Customers.csv")
if uploaded is not None:
    data = pd.read_csv(uploaded)
elif default_path.exists():
    data = pd.read_csv(default_path)
else:
    st.info("Upload a CSV file to begin. Expected columns: Annual Income (k$), Spending Score (1-100).")
    st.stop()

try:
    k_values = list(range(2, min(11, len(data))))
    scores = compare_cluster_counts(data, k_values)
except (ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

suggested = int(scores.loc[scores.silhouette.idxmax(), "k"])
k = st.sidebar.slider("Number of clusters", min_value=2, max_value=min(10, len(data)-1), value=suggested)
result = fit_segmentation(data, n_clusters=k)
m1, m2, m3 = st.columns(3)
m1.metric("Customers", result["metrics"]["n_samples"])
m2.metric("Clusters", result["metrics"]["n_clusters"])
m3.metric("Silhouette score", f'{result["metrics"]["silhouette"]:.3f}')

st.subheader("Cluster map")
fig, ax = plt.subplots(figsize=(9, 5))
assigned = result["assignments"]
for cluster_id, group in assigned.groupby("Cluster"):
    ax.scatter(group["Annual Income (k$)"], group["Spending Score (1-100)"], label=f"Cluster {cluster_id}", alpha=.8)
ax.scatter(result["centers"]["Annual Income (k$)"], result["centers"]["Spending Score (1-100)"],
           marker="X", s=220, c="black", label="Centroids")
ax.set_xlabel("Annual income (k$)")
ax.set_ylabel("Spending score")
ax.legend()
ax.grid(alpha=.2)
st.pyplot(fig)
plt.close(fig)

left, right = st.columns(2)
with left:
    st.subheader("Segment profiles")
    st.dataframe(result["summary"], use_container_width=True)
with right:
    st.subheader("Cluster-count diagnostics")
    st.dataframe(scores, use_container_width=True)
st.download_button("Download customer assignments", assigned.to_csv(index=False).encode("utf-8"), "customer_segments.csv", "text/csv")
st.download_button("Download cluster summary", result["summary"].to_csv().encode("utf-8"), "cluster_summary.csv", "text/csv")
