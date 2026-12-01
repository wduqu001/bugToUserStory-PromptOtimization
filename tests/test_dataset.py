"""Dataset contract and idempotent synchronization (no network)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from prompt_evaluation.dataset import (
    DatasetMismatch,
    content_hash,
    load_examples,
    sync_dataset,
)

REAL = "datasets/bug_to_user_story.jsonl"


def write(tmp_path, rows):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def row(bug="b", ref="r", **extra):
    return {"inputs": {"bug_report": bug}, "outputs": {"reference": ref}, **extra}


def test_real_dataset_keeps_bug_report_reference_mapping():
    examples = load_examples(REAL)
    assert len(examples) == 20
    assert all(e.inputs.bug_report and e.outputs.reference for e in examples)


@pytest.mark.parametrize("bad", [
    {"inputs": {}, "outputs": {"reference": "r"}},
    {"inputs": {"bug_report": "b"}, "outputs": {}},
    {"inputs": {"Inputs": "b"}, "outputs": {"Reference Outputs": "r"}},
])
def test_invalid_records_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        load_examples(write(tmp_path, [bad]))


def test_hash_is_stable_and_content_sensitive(tmp_path):
    a = load_examples(write(tmp_path, [row("x"), row("y")]))
    b = load_examples(write(tmp_path, [row("x"), row("y")]))
    c = load_examples(write(tmp_path, [row("x"), row("z")]))
    assert content_hash(a) == content_hash(b) != content_hash(c)


def client_with(existing_hash=None, exists=True):
    client = MagicMock()
    client.has_dataset.return_value = exists
    client.read_dataset.return_value = SimpleNamespace(
        id="ds-1", metadata={"content_hash": existing_hash} if existing_hash else {}
    )
    client.create_dataset.return_value = SimpleNamespace(id="ds-2")
    return client


def test_creates_dataset_and_forwards_fields_and_metadata(tmp_path):
    examples = load_examples(write(tmp_path, [row(metadata={"domain": "x"})]))
    client = client_with(exists=False)

    assert sync_dataset(client, "name", examples) == "created"

    assert client.create_dataset.call_args.kwargs["metadata"]["content_hash"] == content_hash(examples)
    sent = client.create_examples.call_args.kwargs["examples"]
    assert sent == [{"inputs": {"bug_report": "b"}, "outputs": {"reference": "r"}, "metadata": {"domain": "x"}}]


def test_noop_when_hash_matches(tmp_path):
    examples = load_examples(write(tmp_path, [row()]))
    client = client_with(existing_hash=content_hash(examples))

    assert sync_dataset(client, "name", examples) == "unchanged"
    client.create_examples.assert_not_called()
    client.delete_dataset.assert_not_called()


@pytest.mark.parametrize("existing", [None, "different"])
def test_mismatch_refused_without_replace(tmp_path, existing):
    examples = load_examples(write(tmp_path, [row()]))
    client = client_with(existing_hash=existing)

    with pytest.raises(DatasetMismatch):
        sync_dataset(client, "name", examples)
    client.delete_dataset.assert_not_called()
    client.create_examples.assert_not_called()


def test_replace_recreates_dataset(tmp_path):
    examples = load_examples(write(tmp_path, [row()]))
    client = client_with(existing_hash="different")

    assert sync_dataset(client, "name", examples, replace=True) == "replaced"
    client.delete_dataset.assert_called_once_with(dataset_id="ds-1")
    client.create_examples.assert_called_once()


def test_default_name_is_derived_from_content_hash(tmp_path):
    from prompt_evaluation.dataset import default_dataset_name

    a = load_examples(write(tmp_path, [row("x")]))
    b = load_examples(write(tmp_path, [row("y")]))
    assert default_dataset_name("proj", content_hash(a)) == f"proj-eval-{content_hash(a)[:8]}"
    assert default_dataset_name("proj", content_hash(a)) != default_dataset_name("proj", content_hash(b))
