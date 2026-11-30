"""prompt-eval command line: local validation first, LangSmith operations opt-in."""
import argparse
import os
import sys
from typing import List, Optional

from dotenv import load_dotenv

from . import pull_prompts
from .dataset import DatasetMismatch, content_hash, default_dataset_name, load_examples, sync_dataset
from .langsmith_gateway import LangSmithGateway
from .prompt_repository import PromptContractError, load_prompt_file, validate_prompt_data
from .push_prompts import PROMPTS_FILE, build_chat_prompt_template, push_prompt_to_langsmith
from .runner import DEFAULT_SAMPLE, run_experiment

DATASET_FILE = "datasets/bug_to_user_story.jsonl"
DEFAULT_PROMPT_FILES = ["prompts/bug_to_user_story_v1.yml", "prompts/bug_to_user_story_v2.yml"]
DEFAULT_PULL_ID = "leonanluppi/bug_to_user_story_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prompt-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    val = sub.add_parser("validate", help="Validate local prompts and dataset (offline)")
    val.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPT_FILES)
    val.add_argument("--dataset", default=DATASET_FILE)

    prompt = sub.add_parser("prompt", help="Pull or push prompts on the LangSmith Hub")
    psub = prompt.add_subparsers(dest="action", required=True)
    psub.add_parser("pull", help=f"Pull {DEFAULT_PULL_ID} into prompts/")
    push = psub.add_parser("push", help="Push a prompt from the v2 YAML (private unless --public)")
    push.add_argument("name")
    push.add_argument("--public", action="store_true", help="Publish publicly (default: private)")

    ds = sub.add_parser("dataset", help="Dataset operations")
    dsub = ds.add_subparsers(dest="action", required=True)
    sync = dsub.add_parser("sync", help="Create the dataset, or no-op if unchanged")
    sync.add_argument("--name", default=None)
    sync.add_argument("--replace", action="store_true", help="Delete and recreate on mismatch (deletes its experiments)")

    ev = sub.add_parser("evaluate", help="Run a LangSmith experiment (calls paid models)")
    ev.add_argument("prompt", help="Hub identifier; a bare name is your own prompt (owner/name needs --trust-public)")
    ev.add_argument("--trust-public", action="store_true", help="Allow pulling a prompt by owner/name (deserializes it)")
    ev.add_argument("--name", default=None, help="Dataset name (default: derived from the dataset content hash)")
    ev.add_argument("--limit", type=int, default=DEFAULT_SAMPLE, help="Number of examples")
    ev.add_argument("--full", action="store_true", help="Evaluate the whole dataset")
    return parser


def _dataset_name(explicit: Optional[str], examples) -> str:
    project = os.getenv("LANGCHAIN_PROJECT", "prompt-optimization-challenge-resolved")
    return explicit or default_dataset_name(project, content_hash(examples))


def cmd_validate(args) -> int:
    try:
        examples = load_examples(args.dataset)
        keys = {"bug_report"}
        fixture = {"bug_report": examples[0].inputs.bug_report}
        for path in args.prompts:
            for name, data in load_prompt_file(path).items():
                validate_prompt_data(name, data, keys)
                build_chat_prompt_template(data).invoke(fixture)
                print(f"OK prompt {name} ({path})")
        print(f"OK dataset {args.dataset}: {len(examples)} examples, hash {content_hash(examples)[:8]}")
        return 0
    except (PromptContractError, ValueError, OSError) as exc:
        print(f"FAIL {exc}")
        return 1


def cmd_prompt(args) -> int:
    if args.action == "pull":
        return pull_prompts.main()
    data = load_prompt_file(PROMPTS_FILE).get(args.name)
    if data is None:
        print(f"FAIL {args.name} not found in {PROMPTS_FILE}")
        return 1
    ok = push_prompt_to_langsmith(args.name, data, is_public=args.public)
    return 0 if ok else 1


def cmd_dataset(args) -> int:
    from langsmith import Client

    try:
        examples = load_examples(DATASET_FILE)
        name = _dataset_name(args.name, examples)
        status = sync_dataset(Client(), name, examples, replace=args.replace)
    except (ValueError, DatasetMismatch) as exc:
        print(f"FAIL {exc}")
        return 1
    print(f"dataset {name}: {status}")
    return 0


def cmd_evaluate(args) -> int:
    from langsmith import Client

    from .utils import get_llm

    client = Client()
    try:
        examples = load_examples(DATASET_FILE)
        name = _dataset_name(args.name, examples)
        sync_dataset(client, name, examples)
    except (ValueError, DatasetMismatch) as exc:
        print(f"FAIL {exc}")
        return 1

    chain = LangSmithGateway(client).pull(args.prompt, trust_public=args.trust_public) | get_llm(temperature=0)
    results = run_experiment(
        client,
        chain,
        prompt_name=args.prompt.split("/")[-1],
        dataset_name=name,
        model=os.getenv("LLM_MODEL", "unknown"),
        dataset_hash=content_hash(examples),
        limit=None if args.full else args.limit,
    )
    print(f"Experiment: {results.experiment_name}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    handler = {"validate": cmd_validate, "prompt": cmd_prompt, "dataset": cmd_dataset, "evaluate": cmd_evaluate}
    return handler[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
