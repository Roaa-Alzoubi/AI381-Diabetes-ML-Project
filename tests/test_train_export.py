"""Real training on synthetic data: runs are logged, gate bootstraps, export works."""
import joblib
from sklearn.pipeline import Pipeline

from src import config
from src.export import export
from src.promote import run_gate
from src.train import build_models, train_batch


def test_train_logs_three_runs_with_required_metrics_and_tags(mlflow_env, synthetic_csv, monkeypatch):
    client, exp = mlflow_env
    monkeypatch.setattr(config, "DATA_PATH", synthetic_csv)
    batch_id, results = train_batch(build_models(rf_n_estimators=10))
    assert {r["model"] for r in results} == {"Logistic-Regression", "Random-Forest", "Gradient-Boosting"}
    runs = client.search_runs([exp])
    assert len(runs) == 3
    for r in runs:
        assert "cv_f1_mean" in r.data.metrics
        assert r.data.tags["training_batch_id"] == batch_id
        assert r.data.tags["model_uri"]


def test_train_gate_export_end_to_end(mlflow_env, synthetic_csv, monkeypatch, tmp_path):
    client, exp = mlflow_env
    monkeypatch.setattr(config, "DATA_PATH", synthetic_csv)
    batch_id, _ = train_batch(build_models(rf_n_estimators=10))
    assert run_gate(client, exp, batch_id)["decision"] == "PROMOTE"
    out = export(str(tmp_path / "models" / "champion.pkl"))
    assert isinstance(joblib.load(out), Pipeline)
