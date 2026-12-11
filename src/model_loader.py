import os
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH",
                            PROJECT_ROOT / "models" / "diabetes_champion_portable.pkl"))

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)
