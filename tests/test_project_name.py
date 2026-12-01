"""The project name comes from LANGSMITH_PROJECT (what .env.example sets)."""
import pytest

from prompt_evaluation.utils import DEFAULT_PROJECT, get_project_name


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)


def test_langsmith_project_is_used(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PROJECT", "mine")
    assert get_project_name() == "mine"


def test_legacy_variable_still_works(monkeypatch):
    monkeypatch.setenv("LANGCHAIN_PROJECT", "old")
    assert get_project_name() == "old"


def test_langsmith_wins_when_both_set(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PROJECT", "new")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "old")
    assert get_project_name() == "new"


def test_empty_values_fall_back_to_default(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PROJECT", "")
    assert get_project_name() == DEFAULT_PROJECT
