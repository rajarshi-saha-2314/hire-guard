"""Review user reports before they can reach the knowledge base.

Usage (from backend/):
    uv run python -m scripts.review_reports list [--all]
    uv run python -m scripts.review_reports approve <report-id> [<report-id> ...]
    uv run python -m scripts.review_reports reject <report-id> [<report-id> ...]

Approving a "scam" report embeds its (already redacted) text into kb_chunks as a
`user_report` example. Rejecting removes it from the knowledge base if it was there.
"""

import argparse
import sys
import uuid

from app.db.session import SessionLocal
from app.services.reports import (
    ReportNotFoundError,
    approve_report,
    list_reports,
    reject_report,
)

PREVIEW_CHARS = 300


def cmd_list(include_reviewed: bool) -> None:
    with SessionLocal() as db:
        reports = list_reports(db, include_reviewed=include_reviewed)
    if not reports:
        print("No reports to review." if not include_reviewed else "No reports.")
        return
    for r in reports:
        text = " ".join(r.text_redacted.split())
        preview = text[:PREVIEW_CHARS] + ("…" if len(text) > PREVIEW_CHARS else "")
        print(f"{r.id}  [{r.user_label}]  {r.review_status}  {r.created_at:%Y-%m-%d %H:%M}")
        print(f"    {preview}\n")
    print(f"{len(reports)} report(s).")


def cmd_review(action: str, ids: list[str]) -> int:
    failures = 0
    with SessionLocal() as db:
        for raw_id in ids:
            try:
                report_id = uuid.UUID(raw_id)
                if action == "approve":
                    chunks = approve_report(db, report_id)
                    print(f"{report_id}: approved ({chunks} chunk(s) added to the KB)")
                else:
                    reject_report(db, report_id)
                    print(f"{report_id}: rejected")
            except (ValueError, ReportNotFoundError):
                print(f"{raw_id}: no such report", file=sys.stderr)
                failures += 1
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    list_cmd = sub.add_parser("list", help="show reports waiting for review")
    list_cmd.add_argument("--all", action="store_true", help="include reviewed reports")
    for action in ("approve", "reject"):
        cmd = sub.add_parser(action, help=f"{action} one or more reports")
        cmd.add_argument("ids", nargs="+")
    args = parser.parse_args()

    if args.command == "list":
        cmd_list(args.all)
    else:
        sys.exit(1 if cmd_review(args.command, args.ids) else 0)


if __name__ == "__main__":
    main()
