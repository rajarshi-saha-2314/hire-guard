from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict:
    # Phase 1: liveness only. DB/Redis/model checks are added once those exist.
    return {"status": "ok"}
