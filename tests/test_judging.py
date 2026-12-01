"""Judge calls use structured output; no JSON text is parsed from the model."""
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from prompt_evaluation import metrics
from prompt_evaluation.judging import F1Result, JudgeResult


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL_SECONDS", "0")


def fake_llm(result=None, error=None):
    llm = MagicMock()
    structured = llm.with_structured_output.return_value
    if error:
        structured.invoke.side_effect = error
    else:
        structured.invoke.return_value = result
    return llm


def test_judge_result_rejects_out_of_range_score():
    with pytest.raises(ValidationError):
        JudgeResult(score=1.5, reasoning="x")


def test_scalar_evaluator_uses_structured_output(monkeypatch):
    llm = fake_llm(JudgeResult(score=0.9, reasoning="ok"))
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    out = metrics.evaluate_clarity("q", "a", "r")

    llm.with_structured_output.assert_called_once_with(JudgeResult)
    assert out == {"score": 0.9, "reasoning": "ok"}


def test_f1_is_computed_from_precision_and_recall(monkeypatch):
    llm = fake_llm(F1Result(precision=0.8, recall=0.4, reasoning="r"))
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    out = metrics.evaluate_f1_score("q", "a", "r")

    llm.with_structured_output.assert_called_once_with(F1Result)
    assert out["score"] == pytest.approx(0.5333, abs=1e-4)
    assert (out["precision"], out["recall"]) == (0.8, 0.4)


def test_f1_zero_when_both_zero(monkeypatch):
    llm = fake_llm(F1Result(precision=0, recall=0, reasoning=""))
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    assert metrics.evaluate_f1_score("q", "a", "r")["score"] == 0.0


def test_model_failure_degrades_to_zero_with_reason(monkeypatch):
    llm = fake_llm(error=RuntimeError("boom"))
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    out = metrics.evaluate_tone_score("bug", "story", "ref")

    assert out["score"] == 0.0
    assert "boom" in out["reasoning"]


def test_rate_limit_is_retried_but_other_errors_are_not(monkeypatch):
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")
    llm = MagicMock()
    structured = llm.with_structured_output.return_value
    structured.invoke.side_effect = [RuntimeError("429 too many requests"), JudgeResult(score=0.7, reasoning="r")]
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    assert metrics.evaluate_precision("q", "a", "r")["score"] == 0.7
    assert structured.invoke.call_count == 2


@pytest.mark.parametrize("name", [
    "evaluate_acceptance_criteria_score",
    "evaluate_user_story_format_score",
    "evaluate_completeness_score",
])
def test_each_rubric_returns_validated_score(monkeypatch, name):
    llm = fake_llm(JudgeResult(score=0.95, reasoning="r"))
    monkeypatch.setattr(metrics, "get_evaluator_llm", lambda: llm)

    assert getattr(metrics, name)("bug", "story", "ref")["score"] == 0.95


@pytest.mark.parametrize("message", ["529 overloaded_error", "Overloaded"])
def test_overloaded_errors_count_as_rate_limits(message):
    from prompt_evaluation.utils import _is_rate_limit_error

    assert _is_rate_limit_error(RuntimeError(message))


def test_claude_judge_uses_native_json_schema_output():
    from unittest.mock import MagicMock as Mock

    from langchain_anthropic import ChatAnthropic

    llm = Mock(spec=ChatAnthropic)
    llm.with_structured_output.return_value.invoke.return_value = JudgeResult(score=0.9, reasoning="ok")

    from prompt_evaluation.judging import judge

    assert judge(llm, "prompt", JudgeResult, "ctx").score == 0.9
    llm.with_structured_output.assert_called_once_with(JudgeResult, method="json_schema")
