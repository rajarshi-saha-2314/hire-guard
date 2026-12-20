#!/bin/sh
# Container start: apply database migrations, then serve the API.
set -e

alembic upgrade head

# Render sets $PORT; default to 8000 locally. exec makes uvicorn PID 1 so it gets signals.
# --proxy-headers: behind Render's proxy, use the real client IP (needed for rate limiting).
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
    --proxy-headers --forwarded-allow-ips="*"
