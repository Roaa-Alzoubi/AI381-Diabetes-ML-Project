"""FastAPI service for diabetes prediction."""

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src import model_loader
from src.data import FEATURES

app = FastAPI(
    title="Diabetes Prediction API",
    description="API for predicting diabetes using the champion ML model.",
    version="1.0.0",
)


class DiabetesInput(BaseModel):
    """Input features required by the diabetes model."""

    model_config = ConfigDict(populate_by_name=True)

    pregnancies: int = Field(alias="Pregnancies", ge=0)
    glucose: float = Field(alias="Glucose", ge=0)
    blood_pressure: float = Field(alias="BloodPressure", ge=0)
    skin_thickness: float = Field(alias="SkinThickness", ge=0)
    insulin: float = Field(alias="Insulin", ge=0)
    bmi: float = Field(alias="BMI", ge=0)
    diabetes_pedigree_function: float = Field(
        alias="DiabetesPedigreeFunction", ge=0
    )
    age: int = Field(alias="Age", ge=0)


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

    model = get_model()
    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    positive_class_index = list(model.classes_).index(1)
    diabetes_probability = float(probabilities[positive_class_index])

    return {
        "prediction": prediction,
        "prediction_label": (
            "Diabetic" if prediction == 1 else "Not diabetic"
        ),
        "diabetes_probability": round(diabetes_probability, 4),
        "message": "This prediction is for informational purposes only, not a medical diagnosis.",
    }
