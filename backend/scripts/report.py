"""Small helper shared by eval scripts: append a dated section to docs/EVAL_RESULTS.md."""

from datetime import UTC, datetime

from app.config import REPO_DIR

EVAL_RESULTS = REPO_DIR / "docs" / "EVAL_RESULTS.md"
_HEADER = (
    "# Evaluation results\n\n"
    "Auto-filled by the scripts in `backend/scripts/`. Newest sections are at the bottom.\n"
)


def append_section(title: str, body: str) -> None:
    if not EVAL_RESULTS.exists():
        EVAL_RESULTS.write_text(_HEADER, encoding="utf-8")
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    with EVAL_RESULTS.open("a", encoding="utf-8") as f:
        f.write(f"\n## {title} ({stamp})\n\n{body.strip()}\n")


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
