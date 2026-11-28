"""All settings in one place (override with environment variables)."""
import os

DATA_PATH = os.getenv("DATA_PATH", "data/diabetes.csv")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "Diabetes-Classification"
MODEL_REGISTRY_NAME = "Diabetes-Classifier"
CHAMPION_ALIAS = "champion"
MIN_GAIN = 0.005                     # candidate CV F1 must beat champion by at least this
EXPORT_PATH = os.getenv("EXPORT_PATH", "models/diabetes_champion_portable.pkl")
SEED = 42

# Exit codes of `python -m src.promote` (so CI can tell "blocked" from "crashed")
EXIT_PROMOTED = 0
EXIT_BLOCKED = 3
