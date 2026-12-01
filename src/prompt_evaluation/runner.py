"""LangSmith experiment runner: target, evaluator wrappers and evaluate() call."""
from typing import Callable, Optional

from langsmith import evaluate

from . import metrics
from .utils import invoke_with_throttle_retry

DEFAULT_SAMPLE = 3

_METRICS = [
    ("f1_score", metrics.evaluate_f1_score),
    ("clarity", metrics.evaluate_clarity),
    ("precision", metrics.evaluate_precision),
    ("tone", metrics.evaluate_tone_score),
    ("acceptance_criteria", metrics.evaluate_acceptance_criteria_score),
    ("user_story_format", metrics.evaluate_user_story_format_score),
    ("completeness", metrics.evaluate_completeness_score),
]


def create_evaluator(key: str, metric_fn: Callable):
    def evaluator(run, example):
        result = metric_fn(
            example.inputs["bug_report"],
            run.outputs["output"],
            example.outputs["reference"],
        )
        return {"key": key, "score": result.get("score", 0), "comment": result.get("reasoning", "")}

    evaluator.__name__ = key
    return evaluator


def build_evaluators():
    return [create_evaluator(key, fn) for key, fn in _METRICS]


def build_target(chain, prompt_name: str):
    def target(inputs: dict):
        response = invoke_with_throttle_retry(
            lambda: chain.invoke(inputs), context=f"eval_{prompt_name}"
        )
        return {"output": response.content}

    return target


def run_experiment(
    client,
    chain,
    *,
    prompt_name: str,
    dataset_name: str,
    model: str,
    dataset_hash: str,
    limit: Optional[int] = DEFAULT_SAMPLE,
    evaluate_fn: Callable = evaluate,
):
    """Run one experiment; limit=None evaluates the whole dataset."""
    data = client.list_examples(dataset_name=dataset_name, limit=limit) if limit else dataset_name
    return evaluate_fn(
        build_target(chain, prompt_name),
        data=data,
        evaluators=build_evaluators(),
        experiment_prefix=f"{prompt_name}-{model}-{dataset_hash[:8]}",
        client=client,
        max_concurrency=1,
    )
