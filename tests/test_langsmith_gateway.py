"""The gateway is the only place that talks to the LangSmith prompt API."""
from unittest.mock import MagicMock

from prompt_evaluation.langsmith_gateway import LangSmithGateway


def test_pull_uses_client_pull_prompt():
    client = MagicMock()
    client.pull_prompt.return_value = "template"

    assert LangSmithGateway(client).pull("owner/name") == "template"
    client.pull_prompt.assert_called_once_with("owner/name")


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
