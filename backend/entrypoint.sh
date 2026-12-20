#!/bin/sh
# Container start: apply database migrations, then serve the API.
set -e

alembic upgrade head

# Render sets $PORT; default to 8000 locally. exec makes uvicorn PID 1 so it gets signals.
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
