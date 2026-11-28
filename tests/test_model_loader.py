import joblib
import pytest

from src import model_loader
from src.data import load_data
from src.train import build_models


def test_missing_model_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(model_loader, "MODEL_PATH", tmp_path / "nope.pkl")
    with pytest.raises(FileNotFoundError, match="Champion model not found"):
        model_loader.load_model()


def test_load_model_returns_working_pipeline(tmp_path, monkeypatch, synthetic_csv):
    X, y = load_data(synthetic_csv)
    path = tmp_path / "m.pkl"
    joblib.dump(build_models(rf_n_estimators=10)["Random-Forest"].fit(X, y), path)
    monkeypatch.setattr(model_loader, "MODEL_PATH", path)
    model = model_loader.load_model()
    assert model.predict(X.iloc[[0]])[0] in (0, 1)
