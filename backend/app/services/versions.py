"""Which model and prompt produced a verdict.

Both go into the verdict cache key, so retraining the model or editing the prompt (in
LangFuse or in prompts/) automatically stops old cached answers from being served. They
are also shown on /health, so it is easy to check what a deployment is running.
"""

import hashlib
from dataclasses import dataclass
from functools import lru_cache

from app.config import get_settings, load_model_metrics
from app.llm.prompts import REASONER_PROMPT, Prompt, get_prompt


@dataclass(frozen=True)
class Versions:
    model: str
    prompt: str


@lru_cache(maxsize=1)
def model_version() -> str:
    """Set at training time (hash of the saved artifact); falls back to hashing the file."""
    path = get_settings().model_path
    version = load_model_metrics(path).get("model_version")
    if version:
        return str(version)
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return "missing"


def prompt_version(prompt: Prompt) -> str:
    if prompt.source == "langfuse" and prompt.version is not None:
        return f"langfuse-v{prompt.version}"
    return f"local-{hashlib.sha256(prompt.text.encode('utf-8')).hexdigest()[:12]}"


def current_versions() -> Versions:
    # get_prompt is served from the LangFuse SDK cache (or the local file), so this is cheap.
    return Versions(model=model_version(), prompt=prompt_version(get_prompt(REASONER_PROMPT)))
