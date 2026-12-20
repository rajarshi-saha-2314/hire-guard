# syntax=docker/dockerfile:1
# Backend image. Stages:
#   base  - Python 3.12 + runtime dependencies + the embedding model baked in
#   dev   - base + dev tools (pytest, ruff); used by `docker compose run backend-dev ...`
#   prod  - base + app code, runs as a non-root user (default target; used by Render)

FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    # The venv lives outside /app so mounting source code over /app (dev) doesn't hide it.
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    FASTEMBED_CACHE_DIR=/opt/fastembed \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

# Dependencies first: this layer is reused as long as pyproject.toml/uv.lock don't change.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Download the ONNX embedding model at build time so a cold start doesn't wait ~2 minutes
# for a 130 MB download (the free Render instance sleeps and cold-starts often).
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/opt/fastembed')"


FROM base AS dev
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project
CMD ["pytest", "-q"]


FROM base AS prod
COPY . .
RUN useradd --create-home --uid 1000 app \
    && chown -R app:app /app \
    && chmod +x /app/entrypoint.sh
USER app
ENV PORT=8000
EXPOSE 8000
ENTRYPOINT ["/app/entrypoint.sh"]
