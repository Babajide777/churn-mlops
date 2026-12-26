"""Aggregates every v1 resource router. New resources are included here."""

from fastapi import APIRouter, Depends, status

from app.api.deps import limit_rate, require_api_key
from app.api.responses import error_responses
from app.api.v1.routes import model, predictions

# Every v1 route can return these; documenting 422 here also replaces FastAPI's
# default {"detail": [...]} schema, which our handlers never send.
api_v1_router = APIRouter(
    # The key is checked first, so callers without one can't use up the limit.
    dependencies=[Depends(require_api_key), Depends(limit_rate)],
    responses=error_responses(
        status.HTTP_401_UNAUTHORIZED,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_429_TOO_MANY_REQUESTS,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    ),
)
api_v1_router.include_router(predictions.router, prefix="/predictions", tags=["predictions"])
api_v1_router.include_router(model.router, prefix="/model", tags=["model"])
