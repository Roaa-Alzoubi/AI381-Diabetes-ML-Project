from typing import ClassVar

import pandas as pd
from fastapi.testclient import TestClient

from src import api
from src.data import FEATURES

client = TestClient(api.app)


def sample_input():
    return {
        "Pregnancies": 2,
        "Glucose": 120,
        "BloodPressure": 70,
        "SkinThickness": 25,
        "Insulin": 80,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 35,
    }


class FakeModel:
    classes_: ClassVar[list[int]] = [0, 1]

    def predict(self, data):
        assert isinstance(data, pd.DataFrame)
        assert list(data.columns) == FEATURES
        return [1]

    def predict_proba(self, data):
        return [[0.2, 0.8]]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_available"] is True
    assert response.json()["status"] == "ok"


def test_predict_endpoint(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())

    response = client.post("/predict", json=sample_input())

    assert response.status_code == 200
    result = response.json()

    assert result["prediction"] == 1
    assert result["prediction_label"] == "Diabetic"
    assert result["diabetes_probability"] == 0.8
    assert "not a medical diagnosis" in result["message"]


def test_predict_rejects_negative_values():
    data = sample_input()
    data["Glucose"] = -10

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_rejects_missing_features():
    data = sample_input()
    del data["Age"]

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_predict_rejects_invalid_input_type():
    data = sample_input()
    data["Glucose"] = "not-a-number"

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_health_returns_503_when_model_unavailable(monkeypatch):
    def unavailable_model():
        raise FileNotFoundError("Champion model not found")

    monkeypatch.setattr(api, "get_model", unavailable_model)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "model_unavailable"
    assert response.json()["detail"]["model_available"] is False


def test_predict_endpoint_with_real_model():
    response = client.post("/predict", json=sample_input())

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["prediction_label"] in ["Diabetic", "Not diabetic"]
    assert 0.0 <= result["diabetes_probability"] <= 1.0
    assert "not a medical diagnosis" in result["message"]


def _boom():
    raise FileNotFoundError("no model")


def test_health_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(api, "get_model", _boom)

    response = client.get("/health")

    assert response.status_code == 503


def test_predict_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(api, "get_model", _boom)

    response = client.post("/predict", json=sample_input())

    assert response.status_code == 503


def test_metrics_endpoint_exposed():
    response = client.get("/metrics")

    assert response.status_code == 200


def test_predict_rejects_unknown_field():
    data = sample_input()
    data["Foo"] = 1

    response = client.post("/predict", json=data)

    assert response.status_code == 422
