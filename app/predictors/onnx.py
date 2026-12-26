"""Serve the ONNX model. Needs neither scikit-learn nor pandas."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from app.predictors.base import ModelLoadError, ModelMetadata
from churn.features.columns import FEATURE_COLS, to_onnx_inputs
from churn.paths import METADATA_FILE, ONNX_FILE


class OnnxPredictor:
    def __init__(self, session: ort.InferenceSession, metadata: ModelMetadata) -> None:
        self._session = session
        self._metadata = metadata

    @classmethod
    def load(cls, folder: Path) -> "OnnxPredictor":
        try:
            metadata = ModelMetadata.model_validate_json((folder / METADATA_FILE).read_bytes())
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1  # the model is tiny; more threads only add overhead
            session = ort.InferenceSession(
                (folder / ONNX_FILE).read_bytes(), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:  # a damaged file can raise almost anything
            raise ModelLoadError(f"Couldn't load the model from {folder}: {error}") from error

        inputs = {model_input.name for model_input in session.get_inputs()}
        if metadata.features != list(FEATURE_COLS) or inputs != set(FEATURE_COLS):
            raise ModelLoadError("The model was trained on different features. Train it again.")
        return cls(session, metadata)

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    def predict(self, customers: Sequence[Mapping[str, object]]) -> list[float]:
        columns: dict[str, Any] = {name: [c[name] for c in customers] for name in FEATURE_COLS}
        outputs = self._session.run(["probabilities"], to_onnx_inputs(columns))
        probabilities: list[float] = np.asarray(outputs[0])[:, 1].tolist()
        return probabilities
