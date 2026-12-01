"""Provider construction: the three providers, and no sampling params for new models."""
import pytest

from prompt_evaluation import utils


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "EVAL_MODEL", "OPENAI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def configure(monkeypatch, provider, **env):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_anthropic_builds_without_temperature_and_with_explicit_max_tokens(monkeypatch):
    configure(monkeypatch, "anthropic", ANTHROPIC_API_KEY="k", LLM_MODEL="claude-haiku-5-5")

    llm = utils.get_llm()

    assert type(llm).__name__ == "ChatAnthropic"
    assert llm.model == "claude-haiku-5-5"
    assert llm.temperature is None
    assert llm.max_tokens == utils.ANTHROPIC_MAX_TOKENS < 128000


def test_anthropic_requires_its_key(monkeypatch):
    configure(monkeypatch, "anthropic")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        utils.get_llm()


def test_eval_llm_uses_eval_model(monkeypatch):
    configure(monkeypatch, "anthropic", ANTHROPIC_API_KEY="k", EVAL_MODEL="claude-sonnet-5-5")
    assert utils.get_eval_llm().model == "claude-sonnet-5-5"


@pytest.mark.parametrize("provider, key_env, model", [
    ("openai", "OPENAI_API_KEY", "gpt-6-luna"),
    ("openai", "OPENAI_API_KEY", "gpt-4o-mini"),
    ("google", "GOOGLE_API_KEY", "gemini-3.8-flash"),
    ("google", "GOOGLE_API_KEY", "gemini-2.5-flash"),  # the class defaults older models to 0.7
])
def test_other_providers_do_not_send_temperature(monkeypatch, provider, key_env, model):
    configure(monkeypatch, provider, LLM_MODEL=model, **{key_env: "k"})
    assert utils.get_llm().temperature is None


def test_unknown_provider_lists_all_three(monkeypatch):
    configure(monkeypatch, "nope")
    with pytest.raises(ValueError, match="openai.*google.*anthropic"):
        utils.get_llm()


def model_of(llm):
    return getattr(llm, "model_name", None) or llm.model


@pytest.mark.parametrize("provider, key_env, target, judge", [
    ("openai", "OPENAI_API_KEY", "gpt-6-luna", "gpt-6.2-sol"),
    ("google", "GOOGLE_API_KEY", "gemini-3.5-flash-lite", "gemini-3.8-flash"),
    ("anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5", "claude-sonnet-5-5"),
])
def test_each_provider_defaults_to_its_own_current_models(monkeypatch, provider, key_env, target, judge):
    configure(monkeypatch, provider, **{key_env: "k"})

    assert utils.resolve_models() == (provider, target, judge)
    assert model_of(utils.get_llm()) == target
    assert model_of(utils.get_eval_llm()) == judge


def test_explicit_env_models_override_defaults(monkeypatch):
    configure(monkeypatch, "anthropic", LLM_MODEL="a", EVAL_MODEL="b")
    assert utils.resolve_models() == ("anthropic", "a", "b")


def test_empty_model_variables_fall_back_to_the_provider_defaults(monkeypatch):
    # .env.example ships LLM_MODEL= and EVAL_MODEL= empty so that LLM_PROVIDER alone selects everything
    configure(monkeypatch, "openai", LLM_MODEL="", EVAL_MODEL="")
    assert utils.resolve_models() == ("openai", "gpt-6-luna", "gpt-6.2-sol")


def test_provider_name_is_case_insensitive_and_gemini_is_an_alias(monkeypatch):
    configure(monkeypatch, "Gemini")
    assert utils.resolve_models() == ("google", "gemini-3.5-flash-lite", "gemini-3.8-flash")
