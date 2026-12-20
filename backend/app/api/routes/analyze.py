from fastapi import APIRouter, Depends

from app.cache.rate_limit import enforce_rate_limit
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from app.services import analyzer

router = APIRouter(prefix="/api", tags=["analyze"])


@router.post("/analyze", response_model=AnalyzeResponse, dependencies=[Depends(enforce_rate_limit)])
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    return await analyzer.analyze(request.text)
