"""FastAPI service for diabetes prediction."""

import logging
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator

from src import model_loader
from src.data import FEATURES

app = FastAPI(
    title="Diabetes Prediction API",
    description="API for predicting diabetes using the champion ML model.",
    version="1.0.0",
)

logger = logging.getLogger("diabetes-api")

Instrumentator().instrument(app).expose(app, endpoint="/metrics")

PREDICTIONS = Counter(
    "diabetes_predictions_total",
    "Predictions by class",
    ["label"],
)


class DiabetesInput(BaseModel):
    """Input features required by the diabetes model."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    pregnancies: int = Field(alias="Pregnancies", ge=0, le=25)
    glucose: float = Field(alias="Glucose", ge=0, le=500)
    blood_pressure: float = Field(alias="BloodPressure", ge=0, le=300)
    skin_thickness: float = Field(alias="SkinThickness", ge=0, le=150)
    insulin: float = Field(alias="Insulin", ge=0, le=1500)
    bmi: float = Field(alias="BMI", ge=0, le=100)
    diabetes_pedigree_function: float = Field(
        alias="DiabetesPedigreeFunction", ge=0, le=5
    )
    age: int = Field(alias="Age", ge=0, le=120)


@lru_cache(maxsize=1)
def get_model():
    """Load the champion model once and reuse it."""
    return model_loader.load_model()


@app.get("/health")
def health():
    """Check whether the API and champion model are ready."""
    try:
        get_model()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "model_unavailable",
                "model_available": False,
            },
        ) from exc

    return {
        "status": "ok",
        "model_available": True,
    }


@app.post("/predict")
def predict(data: DiabetesInput):
    """Predict diabetes from the eight required input features."""
    input_data = pd.DataFrame(
        [data.model_dump(by_alias=True)],
        columns=FEATURES,
    )

    try:
        model = get_model()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Model not available",
        ) from exc

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    positive_class_index = list(model.classes_).index(1)
    diabetes_probability = float(probabilities[positive_class_index])

    label = "Diabetic" if prediction == 1 else "Not diabetic"

    PREDICTIONS.labels(label).inc()
    logger.info(
        "prediction=%s probability=%.4f",
        prediction,
        diabetes_probability,
    )

    return {
        "prediction": prediction,
        "prediction_label": label,
        "diabetes_probability": round(diabetes_probability, 4),
        "message": (
            "This prediction is for informational purposes only, "
            "not a medical diagnosis."
        ),
    }
