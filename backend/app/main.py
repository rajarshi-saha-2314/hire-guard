import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import health
from app.cache.redis_client import close_redis
from app.config import get_settings
from app.ml.predict import load_model

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup so the first user request doesn't pay the loading cost.
    try:
        load_model()
    except FileNotFoundError:
        logger.warning("ML model artifact missing; run `make train`. /health will report it.")
    yield
    # Close pooled connections cleanly on shutdown.
    await close_redis()


settings = get_settings()

app = FastAPI(title="HireGuard", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(health.router)
