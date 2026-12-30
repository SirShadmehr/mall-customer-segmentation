from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from src.mall_segmentation.analysis import FEATURES, cluster_customers, describe_segment

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("Mall Customer Segmentation")
st.caption("Interactive K-Means exploration of customer income and spending patterns.")

uploaded = st.sidebar.file_uploader("Upload Mall_Customers.csv", type=["csv"])
default_path = Path("data/raw/Mall_Customers.csv")
if uploaded is not None:
    data = pd.read_csv(uploaded)
elif default_path.exists():
    data = pd.read_csv(default_path)
else:
    st.info("Upload the CSV to begin. The dataset is intentionally not bundled with this repository.")
    st.stop()

try:
    clean_count = len(data.dropna(subset=FEATURES)) if set(FEATURES).issubset(data.columns) else 0
    if clean_count < 3:
        st.error("At least three rows with valid income and spending values are required.")
        st.stop()
    k = st.sidebar.slider("Number of clusters (k)", 2, min(10, clean_count - 1), min(5, clean_count - 1))
    assigned, summary, centers, score, scaler, model = cluster_customers(data, k)
except Exception as exc:
    st.error(str(exc))
    st.stop()

summary["profile"] = summary.apply(
    lambda row: describe_segment(row, float(assigned[FEATURES[0]].median()),
                                 float(assigned[FEATURES[1]].median())), axis=1
)
a, b, c = st.columns(3)
a.metric("Customers analyzed", f"{len(assigned):,}")
b.metric("Segments", k)
c.metric("Silhouette score", f"{score:.3f}")

st.subheader("Customer segments")
fig, ax = plt.subplots(figsize=(9, 6))
for cluster_id, group in assigned.groupby("Cluster"):
    ax.scatter(group[FEATURES[0]], group[FEATURES[1]], label=f"Cluster {cluster_id}", alpha=.78)
ax.scatter(centers[FEATURES[0]], centers[FEATURES[1]], marker="X", s=220, color="black", label="Centroids")
ax.set_xlabel(FEATURES[0]); ax.set_ylabel(FEATURES[1]); ax.legend()
ax.set_title("K-Means clusters in original feature units")
st.pyplot(fig, clear_figure=True)

st.subheader("Segment profiles")
st.dataframe(summary, use_container_width=True, hide_index=True)
st.subheader("Customer assignments")
st.dataframe(assigned, use_container_width=True, hide_index=True)
st.download_button("Download assignments (CSV)", assigned.to_csv(index=False).encode("utf-8"),
                   "customer_segments.csv", "text/csv")
st.download_button("Download segment profiles (CSV)", summary.to_csv(index=False).encode("utf-8"),
                   "cluster_summary.csv", "text/csv")

with st.expander("Methodology and limitations"):
    st.markdown("""
    - Annual income and spending score are standardized before K-Means.
    - The cluster count is interactive; silhouette score is a diagnostic, not a business objective.
    - Profile labels compare cluster averages with this dataset's medians.
    - K-Means is sensitive to outliers, scaling, initialization, and the selected k.
    - Cluster IDs are arbitrary. Validate business decisions with additional data and experiments.
    """)
