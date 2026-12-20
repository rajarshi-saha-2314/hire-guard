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
