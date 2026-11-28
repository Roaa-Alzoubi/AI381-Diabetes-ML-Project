"""Pure decision logic (your 4 notebook tests + edge cases)."""
import pytest

from src.promotion_gate import evaluate_promotion


def test_candidate_that_meets_threshold_is_promoted():
    assert evaluate_promotion(0.678, 0.690, 0.005)["decision"] == "PROMOTE"


def test_weaker_candidate_is_blocked():
    assert evaluate_promotion(0.678, 0.654, 0.005)["decision"] == "BLOCKED"


def test_gain_below_threshold_is_blocked():
    assert evaluate_promotion(0.678, 0.680, 0.005)["decision"] == "BLOCKED"


def test_exact_threshold_is_promoted():
    assert evaluate_promotion(0.678, 0.683, 0.005)["decision"] == "PROMOTE"


def test_equal_scores_are_blocked():
    assert evaluate_promotion(0.70, 0.70, 0.005)["decision"] == "BLOCKED"


def test_result_contains_improvement_and_reason():
    r = evaluate_promotion(0.60, 0.70, 0.005)
    assert r["improvement"] == pytest.approx(0.10)
    assert r["reason"]
