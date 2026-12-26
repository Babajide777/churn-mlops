"""Compare how fast scikit-learn and ONNX make predictions.

Run it with: uv run python -m churn.export.benchmark
"""

import time
from collections.abc import Callable
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.features.columns import FEATURE_COLS, to_onnx_inputs
from churn.paths import MODEL_FILE, MODELS_DIR, ONNX_FILE


def median_ms(predict: Callable[[], object], repeats: int) -> float:
    predict()  # the first call is always slower, so don't count it
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def benchmark(customers: pd.DataFrame, sizes: tuple[int, ...], repeats: int = 200) -> pd.DataFrame:
    """Time both formats, including the work of preparing each one's input."""
    pipeline = joblib.load(MODELS_DIR / MODEL_FILE)
    session = ort.InferenceSession(MODELS_DIR / ONNX_FILE, providers=["CPUExecutionProvider"])
    rows = {}
    for size in sizes:
        columns = customers[list(FEATURE_COLS)].head(size).to_dict("list")

        def with_sklearn(columns: dict[Any, Any] = columns) -> object:
            return pipeline.predict_proba(pd.DataFrame(columns))

        def with_onnx(columns: dict[Any, Any] = columns) -> object:
            return session.run(["probabilities"], to_onnx_inputs(columns))

        sklearn_ms = median_ms(with_sklearn, repeats)
        onnx_ms = median_ms(with_onnx, repeats)
        rows[size] = {
            "sklearn_ms": sklearn_ms,
            "onnx_ms": onnx_ms,
            "times_faster": sklearn_ms / onnx_ms,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("customers")


def main() -> None:
    print(benchmark(clean(load_raw()), sizes=(1, 100, 1000)).round(3).to_string())


if __name__ == "__main__":
    main()
