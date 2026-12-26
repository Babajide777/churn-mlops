"""Score a saved model on the test set, which training never uses.

promote.py does this for you. Don't change a model because of these scores: that would turn the
test set into training data, and the scores would stop being honest.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score

from churn.features.columns import FEATURE_COLS
from churn.paths import METADATA_FILE, MODEL_FILE
from churn.training.split import Split
from churn.training.threshold import (
    MISSED_CHURNER_COST,
    WASTED_DISCOUNT_COST,
    ThresholdResult,
    evaluate_threshold,
)


class IncompatibleModelError(Exception):
    """The model was trained on different features, so it can't be scored on today's data."""


@dataclass(frozen=True)
class Evaluation:
    metadata: dict[str, Any]
    scores: dict[str, float]
    result: ThresholdResult
    costs: npt.NDArray[np.float64]  # what each test customer cost, to compare two models


def evaluate(folder: Path, data: Split) -> Evaluation:
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata["features"] != list(FEATURE_COLS):
        raise IncompatibleModelError(f"The model in {folder} uses different features.")
    model = joblib.load(folder / MODEL_FILE)

    probabilities = model.predict_proba(data.X_test)[:, 1]
    result = evaluate_threshold(data.y_test, probabilities, metadata["threshold"])
    scores = {
        "test_avg_precision": float(average_precision_score(data.y_test, probabilities)),
        "test_roc_auc": float(roc_auc_score(data.y_test, probabilities)),
        "test_recall": result.recall,
        "test_precision": result.precision,
        "test_cost": result.cost,
    }

    churned = data.y_test.to_numpy() == 1
    flagged = probabilities >= metadata["threshold"]
    costs = np.where(churned & ~flagged, MISSED_CHURNER_COST, 0.0)
    costs = np.where(~churned & flagged, WASTED_DISCOUNT_COST, costs)
    return Evaluation(metadata, scores, result, costs)
