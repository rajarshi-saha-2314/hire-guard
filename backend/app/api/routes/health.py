from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.cache.redis_client import check_redis
from app.db.session import check_db
from app.ml.predict import is_model_loaded
from app.services.versions import current_versions

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> JSONResponse:
    # The DB driver is synchronous, so run it in a thread to keep the event loop free.
    db_ok = await run_in_threadpool(check_db)
    redis_ok = await check_redis()
    model_loaded = is_model_loaded()
    versions = await run_in_threadpool(current_versions)

    healthy = db_ok and redis_ok and model_loaded
    body = {
        "status": "ok" if healthy else "degraded",
        "db": db_ok,
        "redis": redis_ok,
        "model_loaded": model_loaded,
        "model_version": versions.model,
        "prompt_version": versions.prompt,
        "rules_version": versions.rules,
    }
    # 503 lets Docker/Render health checks notice a broken dependency.
    return JSONResponse(body, status_code=200 if healthy else 503)
