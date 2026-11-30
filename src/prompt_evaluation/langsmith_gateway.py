"""Single adapter for LangSmith prompt operations (replaces langchain.hub)."""
from typing import Any, Optional, Sequence

from langsmith import Client


class LangSmithGateway:
    def __init__(self, client: Optional[Client] = None):
        self._client = client or Client()

    def pull(self, identifier: str) -> Any:
        return self._client.pull_prompt(identifier)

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
