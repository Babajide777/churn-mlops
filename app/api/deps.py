"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError, UnsupportedMediaTypeError
from app.predictors import ChurnPredictor
from app.services.prediction import PredictionService


def get_app_settings(request: Request) -> Settings:
    """Settings the running app was built with (lets tests inject their own)."""
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(get_app_settings)]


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
