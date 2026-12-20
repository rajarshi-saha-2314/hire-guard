# Decisions

One line per choice: **choice** — reason.

## Phase 1: Scaffold
- **Repo root is the `hireguard/` folder from the spec** — the git repo (`hire-guard`) already existed with a LICENSE, so files live at its root instead of a nested folder.
- **Python pinned to 3.12 via `.python-version`, `requires-python = ">=3.12,<3.13"`** — the spec fixes 3.12 and the Docker image uses `python:3.12-slim`, so local and prod match.
- **Backend is a uv "virtual" project (no build backend)** — it is an app, not a library; `pythonpath = ["."]` in pytest makes `app` importable without packaging.
- **Ragas lives in a separate `eval` dependency group** — it pulls many heavy packages that the production image and CI never need.
- **Ruff rules E, F, I, B, UP, SIM with line length 100** — a common, beginner-friendly set: real bugs + import order + modern syntax, without style noise.
- **`B008` ignored only under `app/api/`** — FastAPI's `Depends()` in argument defaults is the framework's intended pattern.
- **pytest `asyncio_mode = "auto"`** — async tests need no per-test decorator, which keeps tests short.
- **Local compose credentials `hireguard/hireguard`** — dev-only database inside Docker; real credentials come from `DATABASE_URL`.
- **Makefile commands use `uv run python -m scripts.<name>`** — running scripts as modules lets them `import app...` without path hacks.
- **scikit-learn pinned to `>=1.9,<1.10`** — the newest 1.10 wheel is blocked by Windows Smart App Control on the dev machine; 1.9 is allowed and has the same API.
- **pytest runs with `-p no:langsmith_plugin`** — langsmith (a langchain dependency) auto-loads a pytest plugin we don't use, and its native import broke test collection.
- **`.gitattributes` forces LF for `*.sh` and `Makefile`** — the repo is edited on Windows, but `entrypoint.sh` runs in a Linux container where CRLF breaks the shebang.
- **Compose Postgres published on host port 5433 (`POSTGRES_HOST_PORT`)** — 5432 was already taken by another project's Postgres on this machine; containers still talk on 5432 internally.

## Phase 2: Config + database
- **One `Settings` class (pydantic-settings) holds every env var and threshold, cached with `lru_cache`** — a single place to tune routing/guardrails without code changes, and `.env` is read once.
- **Synchronous SQLAlchemy engine, with async routes calling it via `run_in_threadpool`** — Alembic and scripts are sync anyway, and psycopg's async mode needs a non-default event loop on Windows; one style is simpler to explain.
- **`pool_pre_ping=True` on the engine** — serverless Postgres (Neon) drops idle connections; pre-ping reconnects instead of failing the request.
- **UUID primary keys on all tables** — verdict ids are exposed in URLs (`/api/verdicts/{id}`), and random UUIDs can't be enumerated.
- **Handwritten first migration, verified with `alembic check`** — autogenerate doesn't emit `CREATE EXTENSION vector`; `alembic check` proves models and migration still agree.
- **Alembic reads the URL from app settings, not `alembic.ini`** — one source of truth for `DATABASE_URL`; tests override it via `config.attributes`.
- **HNSW index with `vector_cosine_ops` declared on the model too** — keeps autogenerate from proposing to drop it.
- **Re-ingestion replaces chunks by `doc_id` instead of adding a hash column** — keeps the schema exactly as specified while still making ingestion idempotent.
- **`/health` returns 503 when DB or Redis is down** — Docker/Render health checks only see the status code, so "degraded" must not be a 200.
- **Tests use a separate `hireguard_test` database, created on demand and migrated with Alembic** — running tests never wipes local dev data, and the migration itself gets tested.
- **DB tests skip (not fail) when Postgres is unreachable** — as the spec requires, so unit tests still run on a machine without Docker.
- **Ruff `known-third-party = ["alembic"]`** — the local `alembic/` folder made Ruff sort the real package as first-party.
