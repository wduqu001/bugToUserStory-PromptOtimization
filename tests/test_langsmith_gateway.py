"""The gateway is the only place that talks to the LangSmith prompt API."""
from unittest.mock import MagicMock

from prompt_evaluation.langsmith_gateway import LangSmithGateway


def test_pull_uses_client_pull_prompt():
    client = MagicMock()
    client.pull_prompt.return_value = "template"

    assert LangSmithGateway(client).pull("owner/name") == "template"
    client.pull_prompt.assert_called_once_with("owner/name", dangerously_pull_public_prompt=False)


def test_push_defaults_to_private():
    client = MagicMock()
    client.push_prompt.return_value = "https://smith/x"

    url = LangSmithGateway(client).push(
        "owner/name", "template", description="d", tags=["a"]
    )

    assert url == "https://smith/x"
    client.push_prompt.assert_called_once_with(
        "owner/name", object="template", is_public=False, description="d", tags=["a"]
    )


def test_push_public_only_when_requested():
    client = MagicMock()

    LangSmithGateway(client).push("owner/name", "template", is_public=True)

    assert client.push_prompt.call_args.kwargs["is_public"] is True


def test_pull_refuses_public_owner_name_unless_trusted():
    client = MagicMock()
    gateway = LangSmithGateway(client)

    gateway.pull("owner/name")
    assert client.pull_prompt.call_args.kwargs.get("dangerously_pull_public_prompt", False) is False

    gateway.pull("owner/name", trust_public=True)
    assert client.pull_prompt.call_args.kwargs["dangerously_pull_public_prompt"] is True


def test_pull_prompts_trusts_the_challenge_prompt(monkeypatch):
    from prompt_evaluation import pull_prompts

    gateway = MagicMock()
    gateway.return_value.pull.return_value.model_dump.return_value = {}
    gateway.return_value.pull.return_value.messages = []
    monkeypatch.setattr(pull_prompts, "LangSmithGateway", gateway)
    monkeypatch.setattr(pull_prompts, "check_env_vars", lambda _: True)

    pull_prompts.pull_prompts_from_langsmith()

    gateway.return_value.pull.assert_called_once_with(pull_prompts.PROMPT_ID, trust_public=True)
