import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analyze, health, reports
from app.cache.redis_client import close_redis
from app.config import check_production, get_settings
from app.ml.predict import load_model
from app.observability import tracing

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Refuse to start with settings that would deploy "fine" but leave the app broken.
    check_production(get_settings())
    # Load the model at startup so the first user request doesn't pay the loading cost.
    try:
        load_model()
    except FileNotFoundError:
        logger.warning("ML model artifact missing; run `make train`. /health will report it.")
    yield
    # Close pooled connections and send any buffered traces before the process exits.
    await close_redis()
    tracing.flush()


settings = get_settings()

app = FastAPI(title="HireGuard", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(health.router)
app.include_router(analyze.router)
app.include_router(reports.router)
