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

## Phase 3: Extraction, PII and rules
- **Redact first, then extract and run rules on the redacted text** — matches the graph order, so raw PII never flows further; placeholders keep the useful signal (`<EMAIL@gmail.com>` keeps the domain, `<PHONE>` is still counted).
- **Phone regex accepts only common Indian groupings (10, 5+5, 3+3+4, optional +91/0)** — accepting any separators turned salary ranges like "60000 70000" into phone numbers.
- **Money spans win over phone spans** — "Rs 60000-70000" is a salary, not a phone, so overlapping phone matches are dropped.
- **Email redaction is idempotent** — re-redacting `<EMAIL@x.com>` must not nest placeholders; cached or stored text may pass through twice.
- **Rules are data (`Rule` dataclass with regexes or a small `check` function)** — adding a rule is one entry in a list; the engine never changes.
- **Negation handling (look back 40 chars in the same sentence) only for R1, R2, R8** — legit posts often say "no registration fee" / "we never ask for your OTP"; for R7 the negation *is* the red flag ("no interview").
- **R6 parses the amount and period and compares to per-period limits (₹500/hr, ₹1,500/day, ₹10k/week, ₹1 lakh/month)**; per-task/like/video pay always fires — a plain keyword list can't tell a ₹15,000/month stipend from ₹25,000/week for students.
- **R5 does not match the bare word "urgent"** — "urgent hiring" is common in genuine Indian job posts and would add noise.
- **"application fee" excluded from R1** — genuine government exam notices charge application fees; R1 is a hard rule, so it must be precise.
- **Each rule fires at most once, with a 200-char evidence snippet** — the user sees *why*; the snippet comes from redacted text, so it is safe to store.

## Phase 4: ML model
- **Contact masks normalised to shared tokens (`urltoken`, `emailtoken`, `phonetoken`) in `preprocess.py`** — the dataset uses `#URL_<hash>#` while the API sees `<PHONE>`/raw URLs; one mapping removes train/serve skew and stops thousands of unique hashes from becoming vocabulary.
- **A pasted message is scored as `build_text({"description": text})`** — the same function as training, so there is exactly one code path that turns input into model text.
- **Splits saved as CSV with the built `text` column** — readable in any tool, and later scripts (KB ingestion, evals) reuse the exact training split without recomputing it.
- **Metrics reported at the default 0.5 threshold** — the routing thresholds (0.15 / 0.5 / 0.9) are a separate concern handled in config; the model metric stays standard and comparable.
- **`joblib.dump(..., compress=3)`** — the artifact is 1.0 MB, far below the 20 MB limit, so it can live in git and ship inside the Docker image.
- **Model loaded once with `lru_cache(maxsize=1)` and warmed in the FastAPI lifespan** — avoids reloading per request and moves the load cost out of the first user's request.
- **`/health` reports degraded (503) when the model isn't loaded** — the API can't give ML scores without it, so a deploy missing the artifact should fail its health check.
