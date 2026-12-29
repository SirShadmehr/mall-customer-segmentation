# Mall Customer Segmentation Dashboard

An interactive Streamlit app for exploring customer groups discovered with K-Means.

## Features
- Upload a CSV or load `data/raw/Mall_Customers.csv`.
- Choose the number of clusters and inspect silhouette/inertia diagnostics.
- Explore customer assignments, centroids, and cluster profiles.
- Download customer-level assignments and summary tables.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Required columns: `Annual Income (k$)` and `Spending Score (1-100)`. Optional columns such as CustomerID, Gender, and Age are retained but not used for clustering.

## Methodology
The two selected features are standardized before K-Means. Candidate cluster counts are compared using inertia and Silhouette Score. Cluster IDs are arbitrary; descriptive profiles are relative to the dataset medians. Silhouette is a diagnostic, not proof of business value.

## Data and tests
The dataset is not included. Upload it in the app or place it at `data/raw/Mall_Customers.csv`. Tests use synthetic data; no real-data metrics are claimed. Run `pip install -r requirements-dev.txt && pytest -q`.
