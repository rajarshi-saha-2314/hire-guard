"""Upload the local prompts in prompts/ to LangFuse (label: production).

Usage (from backend/):  uv run python -m scripts.push_prompts

A new LangFuse version is created only when the text actually changed, so the script is
safe to re-run.
"""

import sys

from app.llm.prompts import PROMPT_FILES, load_local_prompt
from app.observability.tracing import get_langfuse

LABEL = "production"


def main() -> None:
    langfuse = get_langfuse()
    if langfuse is None:
        print("LangFuse keys are not set (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY).")
        sys.exit(1)

    for name in PROMPT_FILES:
        text = load_local_prompt(name)
        try:
            current = langfuse.get_prompt(name, label=LABEL, type="text", cache_ttl_seconds=0)
            unchanged = current.prompt.strip() == text
        except Exception:
            unchanged = False  # prompt doesn't exist yet
        if unchanged:
            print(f"{name}: unchanged (version {current.version})")
            continue
        created = langfuse.create_prompt(name=name, prompt=text, labels=[LABEL], type="text")
        print(f"{name}: pushed version {created.version}")
    langfuse.flush()


if __name__ == "__main__":
    main()
