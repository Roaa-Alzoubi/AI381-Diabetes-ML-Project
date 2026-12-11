from src import config

def evaluate_promotion(
    champion_f1: float,
    candidate_f1: float,
    min_gain: float = 0.005
) -> dict:

    improvement = candidate_f1 - champion_f1

    if improvement >= min_gain - 1e-9:
        decision = "PROMOTE"
        reason = "Candidate meets the minimum improvement threshold."
    else:
        decision = "BLOCKED"
        reason = "Candidate does not meet the minimum improvement threshold."

    return {
        "champion_f1": champion_f1,
        "candidate_f1": candidate_f1,
        "improvement": improvement,
        "min_gain": min_gain,
        "decision": decision,
        "reason": reason
    }


def evaluate_mlflow_promotion(
    client,
    model_name: str,
    experiment_id: str,
    batch_id: str,
    min_gain: float = 0.005
) -> dict:

    champion = client.get_model_version_by_alias(
        name=model_name,
        alias=config.CHAMPION_ALIAS
    )

    champion_run_id = champion.tags.get("source_run_id")

    if not champion_run_id:
        raise ValueError(
            "Champion registry version is missing the source_run_id tag."
        )

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        max_results=1000
    )

    champion_runs = [
        r for r in runs
        if r.info.run_id == champion_run_id
    ]

    if not champion_runs:
        raise ValueError(
            "Champion source run was not found in the configured MLflow store. "
            "Check the Tracking URI and database."
        )

    try:
        champion_metrics = client.get_run(champion_run_id).data.metrics
    except Exception:
        raise ValueError(
            "Champion source run was not found in the configured MLflow store. "
            "Check the Tracking URI and database."
        )

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        max_results=1000,
    )

    if "cv_f1_mean" not in champion_metrics:
        raise ValueError("Champion run is missing cv_f1_mean.")

    champion_f1 = champion_metrics["cv_f1_mean"]

    candidates = [
        r for r in runs
        if r.info.run_id != champion_run_id
        and r.data.tags.get("training_batch_id") == batch_id
        and "cv_f1_mean" in r.data.metrics
    ]

    if not candidates:
        raise ValueError(
            "No candidate models with cv_f1_mean found in this training batch."
        )

    best_candidate = max(
        candidates,
        key=lambda r: r.data.metrics["cv_f1_mean"]
    )

    candidate_f1 = best_candidate.data.metrics["cv_f1_mean"]

    result = evaluate_promotion(
        champion_f1=champion_f1,
        candidate_f1=candidate_f1,
        min_gain=min_gain
    )

    result.update({
        "champion_version": champion.version,
        "champion_run_id": champion_run_id,
        "candidate_run_id": best_candidate.info.run_id,
        "candidate_name": best_candidate.data.tags.get(
            "mlflow.runName", "Unknown"
        )
    })

    return result
