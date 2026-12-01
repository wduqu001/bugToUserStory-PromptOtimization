"""Experiment runner contracts: what the target and evaluators read and return."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from prompt_evaluation import runner


def example(bug="the bug", ref="the reference"):
    return SimpleNamespace(inputs={"bug_report": bug}, outputs={"reference": ref})


def test_evaluator_reads_bug_report_reference_and_output():
    seen = {}

    def metric(question, answer, reference):
        seen.update(question=question, answer=answer, reference=reference)
        return {"score": 0.8, "reasoning": "why"}

    out = runner.create_evaluator("clarity", metric)(
        SimpleNamespace(outputs={"output": "the story"}), example()
    )

    assert seen == {"question": "the bug", "answer": "the story", "reference": "the reference"}
    assert out == {"key": "clarity", "score": 0.8, "comment": "why"}


def test_target_passes_inputs_and_returns_output(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL_SECONDS", "0")
    chain = MagicMock()
    chain.invoke.return_value = AIMessage(content="story")

    assert runner.build_target(chain, "p")({"bug_report": "b"}) == {"output": "story"}
    chain.invoke.assert_called_once_with({"bug_report": "b"})


def test_evaluator_keys_cover_every_metric():
    keys = [e.__name__ for e in runner.build_evaluators()]
    assert keys == ["f1_score", "clarity", "precision", "tone",
                    "acceptance_criteria", "user_story_format", "completeness"]


def run(limit, **kw):
    client, fake_evaluate = MagicMock(), MagicMock(return_value="experiment")
    result = runner.run_experiment(
        client, MagicMock(), prompt_name="p_v2", dataset_name="ds", model="m",
        dataset_hash="abcdef1234567890", limit=limit, evaluate_fn=fake_evaluate, **kw,
    )
    return client, fake_evaluate, result


def test_sampled_run_uses_limited_examples_and_tagged_prefix():
    client, fake_evaluate, result = run(3)

    client.list_examples.assert_called_once_with(dataset_name="ds", limit=3)
    kwargs = fake_evaluate.call_args.kwargs
    assert kwargs["data"] is client.list_examples.return_value
    assert kwargs["experiment_prefix"] == "p_v2-m-abcdef12"
    assert kwargs["client"] is client
    assert len(kwargs["evaluators"]) == 7
    assert result == "experiment"


def test_full_run_uses_whole_dataset_by_name():
    client, fake_evaluate, _ = run(None)

    client.list_examples.assert_not_called()
    assert fake_evaluate.call_args.kwargs["data"] == "ds"


def test_default_sample_is_small_and_explicit():
    assert 0 < runner.DEFAULT_SAMPLE <= 5


def test_target_returns_text_when_the_model_adds_thinking_blocks(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL_SECONDS", "0")
    chain = MagicMock()
    chain.invoke.return_value = AIMessage(content=[
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "story"},
    ])

    assert runner.build_target(chain, "p")({"bug_report": "b"}) == {"output": "story"}
