"""CLI wiring: safe defaults for publishing and evaluation size."""
from unittest.mock import MagicMock

from prompt_evaluation import cli, runner


def test_prompt_push_is_private_unless_public_flag(monkeypatch):
    push = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "push_prompt_to_langsmith", push)
    monkeypatch.setenv("USERNAME_LANGSMITH_HUB", "me")

    assert cli.main(["prompt", "push", "bug_to_user_story_v2"]) == 0
    assert push.call_args.kwargs["is_public"] is False

    assert cli.main(["prompt", "push", "bug_to_user_story_v2", "--public"]) == 0
    assert push.call_args.kwargs["is_public"] is True


def test_evaluate_defaults_to_small_sample_and_full_flag_runs_all():
    assert cli.build_parser().parse_args(["evaluate", "p"]).limit == runner.DEFAULT_SAMPLE
    ns = cli.build_parser().parse_args(["evaluate", "p", "--full"])
    assert ns.full is True


def test_dataset_sync_does_not_replace_by_default():
    assert cli.build_parser().parse_args(["dataset", "sync"]).replace is False


def test_evaluate_public_pull_needs_explicit_flag():
    parser = cli.build_parser()
    assert parser.parse_args(["evaluate", "p"]).trust_public is False
    assert parser.parse_args(["evaluate", "p", "--trust-public"]).trust_public is True
