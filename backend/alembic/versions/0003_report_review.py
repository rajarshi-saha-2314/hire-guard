"""Moderate user reports: they stay out of the knowledge base until a human approves them.

Reports submitted before this migration were embedded without review, so their chunks are
removed; they come back only if approved with scripts/review_reports.py.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "user_reports",
        sa.Column("reviewed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.add_column(
        "user_reports",
        sa.Column("review_status", sa.String(10), nullable=False, server_default="pending"),
    )
    op.add_column(
        "user_reports", sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.create_index("ix_user_reports_reviewed", "user_reports", ["reviewed"])
    op.execute("DELETE FROM kb_chunks WHERE source_type = 'user_report'")


def downgrade() -> None:
    op.drop_index("ix_user_reports_reviewed", table_name="user_reports")
    op.drop_column("user_reports", "reviewed_at")
    op.drop_column("user_reports", "review_status")
    op.drop_column("user_reports", "reviewed")
