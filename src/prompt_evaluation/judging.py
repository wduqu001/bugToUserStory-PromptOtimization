"""Structured judge results and the single call path for LLM-as-judge."""
from typing import Type, TypeVar

from pydantic import BaseModel, Field

from .utils import invoke_with_throttle_retry

R = TypeVar("R", bound=BaseModel)


class JudgeResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class F1Result(BaseModel):
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


def judge(llm, prompt: str, result_model: Type[R], context: str) -> R:
    from langchain_anthropic import ChatAnthropic

    # Claude 5.5 rejects forced tool calls, and the fallback only works if the model chooses to call the tool.
    kwargs = {"method": "json_schema"} if isinstance(llm, ChatAnthropic) else {}
    structured = llm.with_structured_output(result_model, **kwargs)
    return invoke_with_throttle_retry(lambda: structured.invoke(prompt), context=context)
