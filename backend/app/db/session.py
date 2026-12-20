"""SQLAlchemy engine and session factory.

We use the synchronous engine: Alembic is sync, scripts are sync, and async routes
push DB work into a thread pool (see services/analyzer.py). One style is easier to explain.
"""

from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


# pool_pre_ping tests each pooled connection before use: Neon closes idle connections when
# its compute scales to zero, and without the ping the first query after that would fail.
# pool_recycle replaces connections older than 5 minutes for the same reason.
engine = create_engine(get_settings().database_url, pool_pre_ping=True, pool_recycle=300)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db() -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
