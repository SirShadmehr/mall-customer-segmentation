# Mall Customer Segmentation Dashboard

An interactive Streamlit app for exploring K-Means customer segments. This repository focuses on visualization and business-facing interpretation, complementing the reusable CLI workflow in the sibling `customer-segmentation-kmeans` repository.

## Features
- Upload a Mall Customers CSV or read `data/raw/Mall_Customers.csv`.
- Interactively choose the number of clusters.
- Visualize cluster assignments and centroids in original units.
- Review segment sizes and income/spending profiles.
- Download customer-level assignments and segment summaries.
- Input validation and automated tests.

## Run locally
```bash
git clone https://github.com/SirShadmehr/mall-customer-segmentation.git
cd mall-customer-segmentation
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload the CSV in the app, or place it at `data/raw/Mall_Customers.csv`. The raw dataset is excluded from Git; download it from a source whose license permits your intended use.

## Methodology
Annual income and spending score are standardized before fitting K-Means. The app reports silhouette score as a diagnostic. Segment descriptions compare cluster mean income and spending with dataset medians; they are descriptive, not predictive or causal.

## Limitations
K-Means is sensitive to outliers, scaling, initialization, and k. Silhouette score alone does not establish business usefulness. Cluster IDs are arbitrary. Validate marketing decisions with additional evidence and experiments; do not treat exploratory segments as definitive judgments about individuals.

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
Tests use synthetic data and do not require the external CSV.
