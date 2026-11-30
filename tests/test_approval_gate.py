"""Approval follows the spec: each of the four criteria metrics must be >= 0.9."""
import pytest

from prompt_evaluation.evaluate import check_approval

OK = {"tone": 0.9, "acceptance_criteria": 0.95, "user_story_format": 0.92, "completeness": 0.91}


def test_all_four_at_threshold_passes():
    assert check_approval(OK) == (True, [])


@pytest.mark.parametrize("metric", list(OK))
def test_one_metric_below_threshold_fails_even_with_high_mean(metric):
    passed, failing = check_approval({**OK, metric: 0.89, "f1_score": 1.0, "clarity": 1.0})
    assert not passed
    assert failing == [metric]


def test_missing_metric_counts_as_failing():
    scores = {k: v for k, v in OK.items() if k != "completeness"}
    assert check_approval(scores) == (False, ["completeness"])
