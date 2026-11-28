"""Export the current champion to models/diabetes_champion_portable.pkl (used by the API / Docker)."""
import os

import joblib
import mlflow
import mlflow.sklearn

from src import config


def export(path: str | None = None) -> str:
    path = path or config.EXPORT_PATH
    model = mlflow.sklearn.load_model(
        f"models:/{config.MODEL_REGISTRY_NAME}@{config.CHAMPION_ALIAS}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(model, path)
    print(f"Exported champion -> {path}")
    return path


if __name__ == "__main__":
    mlflow.set_tracking_uri(config.TRACKING_URI)
    export()
