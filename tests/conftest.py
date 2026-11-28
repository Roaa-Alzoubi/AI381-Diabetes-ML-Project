import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src import config
from src.data import FEATURES, TARGET


def make_synthetic_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Small fake dataset with the same columns as the real one (the real CSV is not needed)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Pregnancies": rng.integers(0, 12, n),
        "Glucose": rng.integers(70, 200, n),
        "BloodPressure": rng.integers(50, 110, n),
        "SkinThickness": rng.integers(0, 50, n),
        "Insulin": rng.integers(0, 300, n),
        "BMI": rng.uniform(18, 50, n).round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 2, n).round(3),
        "Age": rng.integers(21, 80, n),
    })
    df[TARGET] = (df["Glucose"] + rng.normal(0, 25, n) > 130).astype(int)
    return df[FEATURES + [TARGET]]


@pytest.fixture
def synthetic_csv(tmp_path):
    path = tmp_path / "diabetes.csv"
    make_synthetic_df().to_csv(path, index=False)
    return str(path)


@pytest.fixture
def mlflow_env(tmp_path):
    """A brand-new temporary MLflow store for every test (never touches your real mlflow.db)."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp_id = mlflow.create_experiment(
        config.EXPERIMENT_NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    return MlflowClient(), exp_id
