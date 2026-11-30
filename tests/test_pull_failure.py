"""A failed pull must not overwrite the saved prompt files."""
from prompt_evaluation import pull_prompts


def test_missing_api_key_does_not_write_any_file(monkeypatch):
    saved = []
    monkeypatch.setattr(pull_prompts, "check_env_vars", lambda _: False)
    monkeypatch.setattr(pull_prompts, "save_yaml", lambda *a, **k: saved.append(a))

    assert pull_prompts.pull_prompts_from_langsmith() is None
    assert pull_prompts.main() == 1
    assert saved == []
