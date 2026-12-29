import numpy as np
import pandas as pd
import pytest
from src.mall_segmentation.analysis import FEATURES, cluster_customers, prepare_data, describe_segment

def sample():
    rng = np.random.default_rng(42)
    x = rng.normal([22, 20], [2, 3], (20, 2))
    y = rng.normal([78, 80], [3, 2], (20, 2))
    return pd.DataFrame(np.vstack([x, y]), columns=FEATURES)

def test_cluster_outputs():
    assigned, summary, centers, score, scaler, model = cluster_customers(sample(), 2)
    assert len(assigned) == 40
    assert assigned.Cluster.nunique() == 2
    assert summary.customer_count.sum() == 40
    assert centers.shape == (2, 2)
    assert -1 <= score <= 1

def test_missing_values_are_removed():
    frame = sample()
    frame.loc[0, FEATURES[0]] = np.nan
    assert len(prepare_data(frame)) == 39

def test_bad_schema_and_cluster_count():
    with pytest.raises(ValueError):
        prepare_data(pd.DataFrame({"age": [20, 30, 40]}))
    with pytest.raises(ValueError):
        cluster_customers(sample(), 40)

def test_profile_label():
    assert "higher income" in describe_segment(
        {"mean_income": 90, "mean_spending": 10}, 50, 50
    )
