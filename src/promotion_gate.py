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
