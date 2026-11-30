"""Helper utilities for the prompt optimization project."""

import os
import yaml
import time
import random
import threading
from typing import Dict, Any, Optional, Callable, TypeVar
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

T = TypeVar("T")
_invoke_lock = threading.Lock()
_last_invoke_timestamp = 0.0


DEFAULT_PROJECT = "prompt-optimization-challenge-resolved"


def get_project_name() -> str:
    """LANGSMITH_PROJECT (as in .env.example), falling back to the legacy LANGCHAIN_PROJECT."""
    return os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or DEFAULT_PROJECT


def load_yaml(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Load a YAML file.

    Args:
        file_path: Path to the YAML file.

    Returns:
        Parsed YAML data or None if loading fails.
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return data
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        return None
    except yaml.YAMLError as e:
        print(f"❌ YAML parsing error: {e}")
        return None
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return None


def save_yaml(data: Dict[str, Any], file_path: str) -> bool:
    """
    Save data to a YAML file.

    Args:
        data: Data to persist.
        file_path: Destination path for the YAML file.

    Returns:
        True when save succeeds, False otherwise.
    """
    try:
        output_file = Path(file_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, sort_keys=False, indent=2)

        return True
    except Exception as e:
        print(f"❌ Error saving file: {e}")
        return False


def check_env_vars(required_vars: list) -> bool:
    """
    Check that required environment variables exist.

    Args:
        required_vars: List of required variable names.

    Returns:
        True if all variables are present, False otherwise.
    """
    missing_vars = []

    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)

    if missing_vars:
        print("❌ Missing environment variables:")
        for var in missing_vars:
            print(f"   - {var}")
        print("\nConfigure them in the .env file before continuing.")
        return False

    return True


def format_score(score: float, threshold: float = 0.9) -> str:
    """Format a score with a pass/fail indicator."""
    symbol = "✓" if score >= threshold else "✗"
    return f"{score:.2f} {symbol}"


def print_section_header(title: str, char: str = "=", width: int = 50):
    """Print a styled section header."""
    print("\n" + char * width)
    print(title)
    print(char * width + "\n")


def validate_prompt_structure(prompt_data: Dict[str, Any]) -> tuple[bool, list]:
    """Validate the basic structure of a prompt payload."""
    errors = []

    required_fields = ['description', 'system_prompt', 'version']
    for field in required_fields:
        if field not in prompt_data:
            errors.append(f"Missing required field: {field}")

    system_prompt = prompt_data.get('system_prompt', '').strip()
    if not system_prompt:
        errors.append("system_prompt is empty")

    if '[TODO]' in system_prompt:
        errors.append("system_prompt still contains TODOs")

    techniques = prompt_data.get('techniques_applied', [])
    if len(techniques) < 2:
        errors.append(f"At least 2 techniques are required, found: {len(techniques)}")

    return (len(errors) == 0, errors)


DEFAULT_MODELS = {  # provider -> (target model, judge model)
    "openai": ("gpt-6-luna", "gpt-6.2-sol"),
    "google": ("gemini-3.5-flash-lite", "gemini-3.8-flash"),
    "anthropic": ("claude-haiku-5-5", "claude-sonnet-5-5"),
}


def resolve_models() -> tuple[str, str, str]:
    """Return (provider, target model, judge model) from the environment or the provider's defaults."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "gemini":
        provider = "google"
    default_target, default_judge = DEFAULT_MODELS.get(provider, (None, None))
    return provider, os.getenv("LLM_MODEL") or default_target, os.getenv("EVAL_MODEL") or default_judge


ANTHROPIC_MAX_TOKENS = 8192  # ChatAnthropic defaults to 128000, which needs streaming


def get_llm(model: Optional[str] = None):
    """Return a configured LLM instance based on the provider.

    No sampling parameters are sent: the newer OpenAI, Gemini and Claude models
    reject or ignore custom temperature values.
    """
    provider, default_model, _ = resolve_models()
    model_name = model or default_model

    if provider == 'openai':
        from langchain_openai import ChatOpenAI

        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not configured in the .env file.\n"
                "Get one at: https://platform.openai.com/api-keys"
            )

        return ChatOpenAI(model=model_name, api_key=api_key)

    elif provider == 'google':
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not configured in the .env file.\n"
                "Get one at: https://aistudio.google.com/app/apikey"
            )

        # temperature=None is explicit: the class otherwise defaults pre-Gemini-3 models to 0.7
        return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=None)

    elif provider == 'anthropic':
        from langchain_anthropic import ChatAnthropic

        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not configured in the .env file.\n"
                "Create an API key in the Claude Console."
            )

        return ChatAnthropic(model=model_name, api_key=api_key, max_tokens=ANTHROPIC_MAX_TOKENS)

    else:
        raise ValueError(
            f"Provider '{provider}' is not supported.\n"
            f"Set LLM_PROVIDER to 'openai', 'google' or 'anthropic' in the .env file."
        )


def get_eval_llm():
    """Return an evaluation-specific LLM instance using EVAL_MODEL."""
    return get_llm(model=resolve_models()[2])


def _is_rate_limit_error(error: Exception) -> bool:
    """Heuristic detection for provider/API rate-limit errors."""
    text = str(error).lower()
    markers = [
        "429",
        "too many requests",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "quota exceeded",
        "overloaded",
    ]
    return any(marker in text for marker in markers)


def invoke_with_throttle_retry(callable_fn: Callable[[], T], context: str = "LLM call") -> T:
    """Invoke an LLM call with global pacing and retry/backoff.

    Environment variables (optional):
    - LLM_MIN_INTERVAL_SECONDS (default: 1.0)
    - LLM_MAX_RETRIES (default: 6)
    - LLM_BACKOFF_BASE_SECONDS (default: 2.0)
    - LLM_MAX_BACKOFF_SECONDS (default: 45.0)
    """
    min_interval = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "1.0"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "6"))
    backoff_base = float(os.getenv("LLM_BACKOFF_BASE_SECONDS", "2.0"))
    max_backoff = float(os.getenv("LLM_MAX_BACKOFF_SECONDS", "45.0"))

    global _last_invoke_timestamp

    for attempt in range(max_retries + 1):
        with _invoke_lock:
            now = time.time()
            elapsed = now - _last_invoke_timestamp
            wait_for = max(0.0, min_interval - elapsed)
            if wait_for > 0:
                time.sleep(wait_for)

            # Reserve slot timestamp before call to keep global pacing deterministic.
            _last_invoke_timestamp = time.time()

        try:
            return callable_fn()
        except Exception as exc:
            is_rate_limit = _is_rate_limit_error(exc)
            has_more_attempts = attempt < max_retries

            if not has_more_attempts or not is_rate_limit:
                raise

            backoff = min(max_backoff, backoff_base * (2 ** attempt))
            jitter = random.uniform(0, min(1.0, backoff * 0.25))
            sleep_time = backoff + jitter
            print(
                f"⚠️  {context}: limite de taxa detectado, tentativa {attempt + 1}/{max_retries + 1}. "
                f"Aguardando {sleep_time:.1f}s..."
            )
            time.sleep(sleep_time)

    # Defensive fallback (the loop either returns or raises).
    raise RuntimeError(f"{context}: falha inesperada no controle de retry")
