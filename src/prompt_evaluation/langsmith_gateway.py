"""Single adapter for LangSmith prompt operations (replaces langchain.hub)."""
from typing import Any, Optional, Sequence

from langsmith import Client


class LangSmithGateway:
    def __init__(self, client: Optional[Client] = None):
        self._client = client or Client()

    def pull(self, identifier: str, *, trust_public: bool = False) -> Any:
        # The SDK refuses any owner/name identifier unless this flag is set
        # (it deserializes the prompt, so only trusted prompts should be pulled).
        return self._client.pull_prompt(identifier, dangerously_pull_public_prompt=trust_public)

    def push(
        self,
        identifier: str,
        template: Any,
        *,
        is_public: bool = False,
        description: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> str:
        return self._client.push_prompt(
            identifier,
            object=template,
            is_public=is_public,
            description=description,
            tags=tags,
        )
