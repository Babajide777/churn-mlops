"""Shared FastAPI dependencies."""

import secrets
from typing import Annotated

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader

from app.core.config import Settings
from app.core.exceptions import (
    AuthenticationError,
    ModelUnavailableError,
    RateLimitError,
    UnsupportedMediaTypeError,
)
from app.core.rate_limit import RateLimiter
from app.predictors import ChurnPredictor
from app.services.prediction import PredictionService


def get_app_settings(request: Request) -> Settings:
    """Settings the running app was built with (lets tests inject their own)."""
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


# auto_error=False, so a missing key gives our error shape instead of FastAPI's.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    settings: SettingsDep, provided: Annotated[str | None, Security(_api_key_header)]
) -> None:
    if settings.api_key is None:  # only possible locally; see Settings
        return
    expected = settings.api_key.get_secret_value()
    # compare_digest takes the same time whether the first or last character is wrong.
    if provided is None or not secrets.compare_digest(provided.encode(), expected.encode()):
        raise AuthenticationError("Send a valid key in the X-API-Key header.")


def limit_rate(request: Request) -> None:
    limiter: RateLimiter = request.app.state.rate_limiter
    wait = limiter.seconds_to_wait()
    if wait > 0:
        raise RateLimitError(
            f"Too many requests. Try again in {wait} seconds.", headers={"Retry-After": str(wait)}
        )


def get_prediction_service(request: Request) -> PredictionService:
    predictor: ChurnPredictor | None = request.app.state.predictor
    if predictor is None:
        raise ModelUnavailableError("No model is loaded. Try again later.")
    return PredictionService(predictor, request.app.state.prediction_log)


PredictionServiceDep = Annotated[PredictionService, Depends(get_prediction_service)]


def require_json(request: Request) -> None:
    """Reject bodies of any other media type with 415, not 422."""
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise UnsupportedMediaTypeError(
            "Request body must be application/json.", details={"expected": "application/json"}
        )
