"""Store guardrail notes and the claimed company on verdicts, so GET /api/verdicts/{id}
returns the same result the user saw.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "verdicts",
        sa.Column(
            "guardrail_notes",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column("verdicts", sa.Column("company_claimed", sa.String(255), nullable=True))


def downgrade() -> None:
    op.drop_column("verdicts", "company_claimed")
    op.drop_column("verdicts", "guardrail_notes")
