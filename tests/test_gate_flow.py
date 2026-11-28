"""Gate + registry behaviour against a temporary MLflow (fake runs with chosen F1 scores)."""
import mlflow
import mlflow.sklearn
import pytest
from sklearn.dummy import DummyClassifier

from src import config
from src.promote import run_gate


def fake_run(name, f1, batch_id):
    """Log a run that looks like what src.train produces, with a chosen cv_f1_mean."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_metric("cv_f1_mean", f1)
        mlflow.set_tag("training_batch_id", batch_id)
        model = DummyClassifier().fit([[0], [1]], [0, 1])
        info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        mlflow.set_tag("model_uri", info.model_uri)
    return run.info.run_id


def champion_version(client):
    return client.get_model_version_by_alias(
        config.MODEL_REGISTRY_NAME, config.CHAMPION_ALIAS).version


def test_first_batch_creates_first_champion_with_best_model(mlflow_env):
    client, exp = mlflow_env
    fake_run("Weak", 0.60, "b1")
    best = fake_run("Strong", 0.70, "b1")
    result = run_gate(client, exp, "b1")
    assert result["decision"] == "PROMOTE"
    mv = client.get_model_version_by_alias(config.MODEL_REGISTRY_NAME, config.CHAMPION_ALIAS)
    assert mv.tags["source_run_id"] == best


def test_better_candidate_replaces_champion(mlflow_env):
    client, exp = mlflow_env
    fake_run("Old", 0.70, "b1")
    run_gate(client, exp, "b1")
    v1 = champion_version(client)
    better = fake_run("New", 0.75, "b2")
    result = run_gate(client, exp, "b2")
    assert result["decision"] == "PROMOTE"
    assert champion_version(client) != v1
    mv = client.get_model_version_by_alias(config.MODEL_REGISTRY_NAME, config.CHAMPION_ALIAS)
    assert mv.tags["source_run_id"] == better


def test_worse_candidate_is_blocked_and_champion_unchanged(mlflow_env):
    client, exp = mlflow_env
    fake_run("Old", 0.70, "b1")
    run_gate(client, exp, "b1")
    v1 = champion_version(client)
    fake_run("Worse", 0.60, "b2")
    assert run_gate(client, exp, "b2")["decision"] == "BLOCKED"
    assert champion_version(client) == v1


def test_small_gain_below_threshold_is_blocked(mlflow_env):
    client, exp = mlflow_env
    fake_run("Old", 0.700, "b1")
    run_gate(client, exp, "b1")
    fake_run("Tiny", 0.702, "b2")
    assert run_gate(client, exp, "b2")["decision"] == "BLOCKED"


def test_custom_min_gain_is_respected(mlflow_env):
    client, exp = mlflow_env
    fake_run("Old", 0.700, "b1")
    run_gate(client, exp, "b1")
    fake_run("Tiny", 0.702, "b2")
    assert run_gate(client, exp, "b2", min_gain=0.001)["decision"] == "PROMOTE"


def test_unknown_batch_raises_clear_error(mlflow_env):
    client, exp = mlflow_env
    fake_run("Old", 0.70, "b1")
    run_gate(client, exp, "b1")
    with pytest.raises(ValueError, match="No candidate models"):
        run_gate(client, exp, "does-not-exist")
