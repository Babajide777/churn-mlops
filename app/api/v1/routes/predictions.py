from fastapi import APIRouter, Depends, status

from app.api.deps import PredictionServiceDep, require_json
from app.api.responses import error_responses
from app.schemas.prediction import (
    MAX_BATCH_SIZE,
    BatchPredictionRequest,
    BatchPredictionResponse,
    Customer,
    PredictionResponse,
)

router = APIRouter(
    dependencies=[Depends(require_json)],
    responses=error_responses(
        status.HTTP_413_CONTENT_TOO_LARGE,
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        status.HTTP_503_SERVICE_UNAVAILABLE,
    ),
)


# Plain `def`, so FastAPI runs the model in a thread and other requests aren't held up.
@router.post("", summary="Predict churn for one customer")
def predict(customer: Customer, service: PredictionServiceDep) -> PredictionResponse:
    return service.predict(customer)


@router.post("/batch", summary=f"Predict churn for up to {MAX_BATCH_SIZE:,} customers")
def predict_batch(
    body: BatchPredictionRequest, service: PredictionServiceDep
) -> BatchPredictionResponse:
    """All or nothing: if one customer is invalid, none are scored and the error says which."""
    return service.predict_batch(body.customers)
