"""Local JSONL dataset contract and idempotent synchronization to LangSmith."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field, ValidationError

SCHEMA_VERSION = 1


class _Inputs(BaseModel, extra="forbid"):
    bug_report: str = Field(min_length=1)


class _Outputs(BaseModel, extra="forbid"):
    reference: str = Field(min_length=1)


class DatasetExample(BaseModel):
    inputs: _Inputs
    outputs: _Outputs
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def payload(self) -> Dict[str, Any]:
        return self.model_dump()


class DatasetMismatch(Exception):
    pass


def default_dataset_name(project: str, digest: str) -> str:
    """Content-addressed name: changed data gets a new dataset, existing ones are never touched."""
    return f"{project}-eval-{digest[:8]}"


def load_examples(path: str | Path) -> List[DatasetExample]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                examples.append(DatasetExample.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not examples:
        raise ValueError(f"{path}: no examples found")
    return examples


def content_hash(examples: List[DatasetExample]) -> str:
    canonical = json.dumps([e.payload() for e in examples], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sync_dataset(client, name: str, examples: List[DatasetExample], *, replace: bool = False) -> str:
    """Return 'created', 'unchanged' or 'replaced'. Never appends to an existing dataset."""
    digest = content_hash(examples)
    status = "created"

    if client.has_dataset(dataset_name=name):
        existing = client.read_dataset(dataset_name=name)
        if (existing.metadata or {}).get("content_hash") == digest:
            return "unchanged"
        if not replace:
            raise DatasetMismatch(
                f"Dataset '{name}' exists with different content (or no content hash). "
                "Use another --name, or --replace to delete it (this also deletes its experiments)."
            )
        client.delete_dataset(dataset_id=existing.id)
        status = "replaced"

    dataset = client.create_dataset(
        name,
        description="Bug report to user story evaluation set",
        metadata={"content_hash": digest, "schema_version": SCHEMA_VERSION},
    )
    client.create_examples(dataset_id=dataset.id, examples=[e.payload() for e in examples])
    return status
