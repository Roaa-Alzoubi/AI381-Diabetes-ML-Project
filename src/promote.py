"""Run the promotion gate for one training batch and, if it approves, update the champion.

Usage:   python -m src.promote --batch-id <uuid>
Exit:    0 = PROMOTED (or first champion), 3 = BLOCKED, anything else = error.

The decision logic itself is in src/promotion_gate.py (unchanged).
"""
import argparse
import sys

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import config
from src.promotion_gate import evaluate_mlflow_promotion


def register_as_champion(client: MlflowClient, run_id: str, cv_f1: float, model_name: str):
    """Register the model logged by `run_id` as a new version and move the champion alias."""
    run = client.get_run(run_id)
    model_uri = run.data.tags.get("model_uri")
    if not model_uri:
        raise ValueError(f"Run {run_id} has no 'model_uri' tag (was it trained with src.train?)")
    registered = mlflow.register_model(model_uri=model_uri, name=config.MODEL_REGISTRY_NAME)
    for key, value in {"source_run_id": run_id, "cv_f1_mean": str(cv_f1),
                       "model_name": model_name}.items():
        client.set_model_version_tag(config.MODEL_REGISTRY_NAME, registered.version, key, value)
    client.set_registered_model_alias(
        config.MODEL_REGISTRY_NAME, config.CHAMPION_ALIAS, registered.version)
    return registered.version


def bootstrap_champion(client: MlflowClient, experiment_id: str, batch_id: str) -> dict:
    """No champion exists yet: the best model of the batch becomes the first champion."""
    runs = [
        r for r in client.search_runs([experiment_id], max_results=1000)
        if r.data.tags.get("training_batch_id") == batch_id and "cv_f1_mean" in r.data.metrics
    ]
    if not runs:
        raise ValueError("No runs with cv_f1_mean found in this training batch.")
    best = max(runs, key=lambda r: r.data.metrics["cv_f1_mean"])
    f1 = best.data.metrics["cv_f1_mean"]
    name = best.data.tags.get("mlflow.runName", "Unknown")
    version = register_as_champion(client, best.info.run_id, f1, name)
    return {"decision": "PROMOTE", "reason": "No champion existed; best model of the batch registered.",
            "candidate_f1": f1, "candidate_name": name, "candidate_run_id": best.info.run_id,
            "champion_version": version}


def run_gate(client: MlflowClient, experiment_id: str, batch_id: str,
             min_gain: float = config.MIN_GAIN) -> dict:
    try:
        client.get_model_version_by_alias(config.MODEL_REGISTRY_NAME, config.CHAMPION_ALIAS)
    except MlflowException:
        return bootstrap_champion(client, experiment_id, batch_id)

    result = evaluate_mlflow_promotion(
        client, config.MODEL_REGISTRY_NAME, experiment_id, batch_id, min_gain)
    if result["decision"] == "PROMOTE":
        result["new_champion_version"] = register_as_champion(
            client, result["candidate_run_id"], result["candidate_f1"], result["candidate_name"])
    return result


if __name__ == "__main__":
    mlflow.set_tracking_uri(config.TRACKING_URI)
    p = argparse.ArgumentParser()
    p.add_argument("--batch-id", required=True)
    p.add_argument("--min-gain", type=float, default=config.MIN_GAIN)
    a = p.parse_args()

    client = MlflowClient()
    experiment = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if experiment is None:
        sys.exit(f"Experiment '{config.EXPERIMENT_NAME}' not found. Run `python -m src.train` first.")

    result = run_gate(client, experiment.experiment_id, a.batch_id, a.min_gain)
    for k, v in result.items():
        print(f"{k}: {v}")
    print(f"\nGATE RESULT: {result['decision']}")
    sys.exit(config.EXIT_PROMOTED if result["decision"] == "PROMOTE" else config.EXIT_BLOCKED)
