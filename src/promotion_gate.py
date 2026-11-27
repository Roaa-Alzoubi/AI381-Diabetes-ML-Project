def evaluate_promotion(
    champion_f1: float,
    candidate_f1: float,
    min_gain: float = 0.005
) -> dict:

    improvement = candidate_f1 - champion_f1

    if improvement >= min_gain:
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
    min_gain: float = 0.005
) -> dict:

    # Get the current Champion
    champion = client.get_model_version_by_alias(
        name=model_name,
        alias="champion"
    )

    champion_run_id = champion.tags["source_run_id"]

    # Get completed MLflow runs
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.cv_f1_mean DESC"]
    )

    # Find Champion F1
    champion_run = next(
        run for run in runs
        if run.info.run_id == champion_run_id
    )

    champion_f1 = champion_run.data.metrics["cv_f1_mean"]

    # Find the best Candidate
    candidates = [
        run for run in runs
        if run.info.run_id != champion_run_id
        and "cv_f1_mean" in run.data.metrics
    ]

    if not candidates:
        raise ValueError("No eligible candidate models found.")

    best_candidate = max(
        candidates,
        key=lambda run: run.data.metrics["cv_f1_mean"]
    )

    candidate_f1 = best_candidate.data.metrics["cv_f1_mean"]

    # Evaluate promotion
    result = evaluate_promotion(
        champion_f1=champion_f1,
        candidate_f1=candidate_f1,
        min_gain=min_gain
    )

    result["champion_run_id"] = champion_run_id
    result["candidate_run_id"] = best_candidate.info.run_id
    result["candidate_name"] = best_candidate.data.tags.get(
        "mlflow.runName", "Unknown"
    )

    return result

