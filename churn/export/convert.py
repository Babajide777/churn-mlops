"""Convert the trained pipeline to ONNX, preprocessing included.

Training does this automatically. To convert a model you've already trained:
    uv run python -m churn.export.convert
"""

from typing import Final

import joblib
import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pandas as pd
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
from skl2onnx import to_onnx, update_registered_converter
from skl2onnx.common.data_types import DoubleTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.pipeline import Pipeline
from xgboost.sklearn import XGBClassifier

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.features.columns import FEATURE_COLS, SCALED_COLS, to_onnx_inputs
from churn.paths import MODEL_FILE, MODELS_DIR, ONNX_FILE

# ONNX works in 32-bit internally, so tiny differences are normal. Anything bigger is a bug.
MAX_DIFFERENCE: Final = 1e-5

# Fixed so the file runs on older runtimes too, not only the newest one.
OPSET: Final = {"": 21, "ai.onnx.ml": 3}

# scikit-learn models convert out of the box; XGBoost has to be registered.
update_registered_converter(
    XGBClassifier,
    "XGBClassifier",
    calculate_linear_classifier_output_shapes,
    convert_xgboost,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)


class ExportError(Exception):
    """The ONNX model doesn't give the same predictions as the original."""


def convert(pipeline: Pipeline, sample: pd.DataFrame) -> bytes:
    """Return the pipeline as ONNX, after checking both agree on every customer in `sample`."""
    model = to_onnx(
        pipeline,
        initial_types=[
            (name, (DoubleTensorType if name in SCALED_COLS else StringTensorType)([None, 1]))
            for name in FEATURE_COLS
        ],
        options={"zipmap": False},
        target_opset=OPSET,
    ).SerializeToString()

    difference = max_difference(pipeline, model, sample)
    if difference > MAX_DIFFERENCE:
        raise ExportError(f"ONNX predictions differ from the original by up to {difference:.6f}")
    return bytes(model)


def max_difference(pipeline: Pipeline, model: bytes, sample: pd.DataFrame) -> float:
    features = sample[list(FEATURE_COLS)]
    original = pipeline.predict_proba(features)[:, 1]
    return float(np.abs(original - predict_onnx(model, features)).max())


def predict_onnx(model: bytes, features: pd.DataFrame) -> npt.NDArray[np.float32]:
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    outputs = session.run(
        ["probabilities"], to_onnx_inputs({name: features[name] for name in FEATURE_COLS})
    )
    probabilities: npt.NDArray[np.float32] = np.asarray(outputs[0])[:, 1]
    return probabilities


def main() -> None:
    pipeline = joblib.load(MODELS_DIR / MODEL_FILE)
    customers = clean(load_raw())
    model = convert(pipeline, customers)
    (MODELS_DIR / ONNX_FILE).write_bytes(model)

    difference = max_difference(pipeline, model, customers)
    print(f"Saved {MODELS_DIR / ONNX_FILE} ({len(model) / 1024:.1f} KB)")
    print(f"Largest difference across {len(customers):,} customers: {difference:.8f}")


if __name__ == "__main__":
    main()
