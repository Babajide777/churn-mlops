"""Train the chosen model, set its threshold and save both.

Run it with: uv run python -m churn.training.train

The test set isn't scored here. It stays untouched until tuning is finished in Stage 4.
"""

import json
from pathlib import Path
from typing import Final

import joblib
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.validate import validate
from churn.features.preprocessing import FEATURE_COLS
from churn.paths import MODELS_DIR
from churn.training.compare import build_folds, choose, compare
from churn.training.models import build_models
from churn.training.split import split
from churn.training.threshold import ThresholdResult, choose_threshold, evaluate_threshold

MODEL_FILE: Final = "model.joblib"
METADATA_FILE: Final = "metadata.json"


def save(model: Pipeline, name: str, result: ThresholdResult, folder: Path) -> None:
    """Save the fitted pipeline, plus the threshold and features needed to use it."""
    joblib.dump(model, folder / MODEL_FILE)
    metadata = {
        "model": name,
        "threshold": result.threshold,
        "features": list(FEATURE_COLS),
        "cv_recall": round(result.recall, 4),
        "cv_precision": round(result.precision, 4),
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def describe(label: str, result: ThresholdResult) -> str:
    return (
        f"{label} {result.threshold:.2f}: caught {result.caught}, missed {result.missed}, "
        f"wasted {result.wasted} | recall {result.recall:.0%}, precision {result.precision:.0%}, "
        f"cost {result.cost:,.0f}"
    )


def main() -> None:
    df = clean(load_raw())
    validate(df)
    data = split(df)

    models = build_models()
    results = compare(models, data.X_train, data.y_train)
    print(results.round(3))
    name = choose(results)
    model = models[name]
    print(f"\nChosen: {name}")

    probabilities = cross_val_predict(
        model, data.X_train, data.y_train, cv=build_folds(), method="predict_proba"
    )[:, 1]
    chosen = choose_threshold(data.y_train, probabilities)
    print(describe("Default threshold", evaluate_threshold(data.y_train, probabilities, 0.5)))
    print(describe("Chosen threshold ", chosen))

    model.fit(data.X_train, data.y_train)
    save(model, name, chosen, MODELS_DIR)
    print(f"\nSaved to {MODELS_DIR}")


if __name__ == "__main__":
    main()
