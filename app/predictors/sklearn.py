"""Serve the scikit-learn pipeline saved by churn.training.train."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.predictors.base import ModelLoadError, ModelMetadata
from churn.features.preprocessing import FEATURE_COLS
from churn.paths import METADATA_FILE, MODEL_FILE


class SklearnPredictor:
    def __init__(self, pipeline: Pipeline, metadata: ModelMetadata) -> None:
        self._pipeline = pipeline
        self._metadata = metadata

    @classmethod
    def load(cls, folder: Path) -> "SklearnPredictor":
        try:
            metadata = ModelMetadata.model_validate_json((folder / METADATA_FILE).read_bytes())
            pipeline = joblib.load(folder / MODEL_FILE)
        except Exception as error:  # a damaged file can raise almost anything
            raise ModelLoadError(f"Couldn't load the model from {folder}: {error}") from error

        if metadata.features != list(FEATURE_COLS):
            raise ModelLoadError("The model was trained on different features. Train it again.")
        return cls(pipeline, metadata)

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def predict(self, features: pd.DataFrame) -> list[float]:
        probabilities: list[float] = self._pipeline.predict_proba(features)[:, 1].tolist()
        return probabilities
