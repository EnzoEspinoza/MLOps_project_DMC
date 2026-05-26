import pytest
import pandas as pd
import numpy as np
from src.features.engineering import FeatureEngineer

@pytest.fixture
def sample_data():
    np.random.seed(42)
    return pd.DataFrame({
        "age": np.random.randint(18, 70, 100),
        "income": np.random.uniform(20000, 150000, 100),
        "credit_score": np.random.randint(300, 850, 100),
        "education": np.random.choice(["bachelor", "master", "phd"], 100),
        "employment_type": np.random.choice(["full_time", "part_time"], 100),
    })

@pytest.fixture
def feature_engineer():
    return FeatureEngineer(
        numerical_cols=["age", "income", "credit_score"],
        categorical_cols=["education", "employment_type"]
    )

def test_fit_transform_shape(feature_engineer, sample_data):
    result = feature_engineer.fit_transform(sample_data)
    assert result.shape == sample_data.shape

def test_numerical_scaling(feature_engineer, sample_data):
    result = feature_engineer.fit_transform(sample_data)
    for col in feature_engineer.numerical_cols:
        assert abs(result[col].mean()) < 0.1
        assert abs(result[col].std() - 1.0) < 0.1

def test_transform_without_fit(feature_engineer, sample_data):
    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        feature_engineer.transform(sample_data)

def test_transform_consistency(feature_engineer, sample_data):
    result_fit = feature_engineer.fit_transform(sample_data)
    result_transform = feature_engineer.transform(sample_data)
    pd.testing.assert_frame_equal(result_fit, result_transform)