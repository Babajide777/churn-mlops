from fastapi import APIRouter, status

from app.api.deps import PredictionServiceDep
from app.api.responses import error_responses
from app.schemas.model import ModelRead

router = APIRouter(responses=error_responses(status.HTTP_503_SERVICE_UNAVAILABLE))


@router.get("", summary="The model in use and how well it performs")
async def get_model(service: PredictionServiceDep) -> ModelRead:
    return service.describe_model()
