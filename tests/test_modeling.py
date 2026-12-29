import pandas as pd
import pytest
from src.mall_segmentation import fit_segmentation, validate_data

def data():
    return pd.DataFrame({
        "Annual Income (k$)": [12, 15, 18, 70, 75, 80, 40, 45, 50],
        "Spending Score (1-100)": [80, 75, 85, 20, 25, 15, 50, 55, 45],
    })

def test_model_produces_profiles():
    result = fit_segmentation(data(), 3)
    assert len(result["assignments"]) == 9
    assert len(result["summary"]) == 3
    assert -1 <= result["metrics"]["silhouette"] <= 1

def test_validation_rejects_missing_feature():
    with pytest.raises(ValueError, match="Missing required"):
        validate_data(pd.DataFrame({"Age": [20, 30, 40]}))

def test_validation_rejects_missing_values():
    frame = data()
    frame.loc[0, "Annual Income (k$)"] = None
    with pytest.raises(ValueError, match="non-missing"):
        validate_data(frame)
