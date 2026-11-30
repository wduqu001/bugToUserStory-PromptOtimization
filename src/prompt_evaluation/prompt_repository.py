"""Local prompt YAML contract: structure and template placeholders, no network."""
from typing import Any, Dict, List, Set

from pydantic import BaseModel, Field, ValidationError

from .push_prompts import build_chat_prompt_template
from .utils import load_yaml


class PromptContractError(ValueError):
    pass


class FewShotExample(BaseModel):
    bug_report: str = Field(min_length=1)
    user_story: str = Field(min_length=1)


class PromptDefinition(BaseModel, extra="allow"):
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    examples: List[FewShotExample] = Field(default_factory=list)
    techniques_applied: List[str] = Field(default_factory=list)


def validate_prompt_data(name: str, data: Dict[str, Any], dataset_input_keys: Set[str]) -> Set[str]:
    """Return the template's input variables; raise if the contract is broken."""
    try:
        PromptDefinition.model_validate(data)
        variables = set(build_chat_prompt_template(data).input_variables)
    except (ValidationError, ValueError) as exc:
        raise PromptContractError(f"{name}: {exc}") from exc

    unknown = variables - dataset_input_keys
    if unknown:
        raise PromptContractError(
            f"{name}: template uses unknown variable(s) {sorted(unknown)}; "
            f"dataset inputs provide {sorted(dataset_input_keys)}"
        )
    return variables


def load_prompt_file(path: str) -> Dict[str, Dict[str, Any]]:
    data = load_yaml(path)
    if not isinstance(data, dict) or not data:
        raise PromptContractError(f"{path}: not a mapping of prompt name to definition (or unreadable YAML)")
    return data
