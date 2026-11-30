"""Local prompt/dataset contracts and the offline `validate` command."""
import socket

import pytest

from prompt_evaluation import cli
from prompt_evaluation.prompt_repository import PromptContractError, validate_prompt_data

GOOD = {
    "system_prompt": "Você é um PM.",
    "user_prompt": "Bug report:\n{bug_report}",
    "examples": [{"bug_report": "b", "user_story": "s"}],
    "techniques_applied": ["a", "b"],
}


def test_valid_definition_is_accepted():
    assert validate_prompt_data("p", GOOD, {"bug_report"}) == {"bug_report"}


@pytest.mark.parametrize("change, message", [
    ({"user_prompt": "{bug_report} {unknown}"}, "unknown"),
    ({"user_prompt": ""}, "user_prompt"),
    ({"system_prompt": ""}, "system_prompt"),
    ({"examples": [{"bug_report": "b"}]}, "user_story"),
    ({"examples": "not a list"}, "examples"),
])
def test_invalid_definitions_are_rejected(change, message):
    with pytest.raises(PromptContractError, match=message):
        validate_prompt_data("p", {**GOOD, **change}, {"bug_report"})


def test_validate_command_passes_on_repository_files_without_network(monkeypatch, capsys):
    def no_network(*a, **k):
        raise AssertionError("validate must not use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    assert cli.main(["validate"]) == 0
    assert "OK" in capsys.readouterr().out


def test_validate_command_fails_on_malformed_yaml(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "p.yml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    assert cli.main(["validate", "--prompts", str(bad)]) == 1
    assert "p.yml" in capsys.readouterr().out
