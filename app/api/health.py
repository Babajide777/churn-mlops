"""Unversioned operational endpoints for load balancers and orchestrators.

- /health: liveness, so the process is up. Never touches dependencies.
- /ready:  readiness, so the model is loaded and the API can answer.
"""

from fastapi import APIRouter, Request, Response, status

from app.api.deps import SettingsDep
from app.schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
async def health() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    summary="Readiness probe",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def ready(request: Request, response: Response, settings: SettingsDep) -> ReadinessResponse:
    is_ready = request.app.state.predictor is not None
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        version=settings.app_version,
        environment=settings.environment,
        checks={"model": "ok" if is_ready else "fail"},
    )
