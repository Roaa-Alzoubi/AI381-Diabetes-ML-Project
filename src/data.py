"""Data loading and the fixed train/test split (same as the notebook)."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

TARGET = "Outcome"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


def load_data(path: str | None = None):
    df = pd.read_csv(path or config.DATA_PATH)
    return df[FEATURES], df[TARGET]


def split(X, y, seed: int = config.SEED):
    return train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
