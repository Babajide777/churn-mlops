"""Tune every model, pick one, set its threshold and save it.

Run it with: uv run python -m churn.training.train

Every run is recorded in MLflow. The test set isn't used here; see evaluate.py.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.validate import validate
from churn.features.preprocessing import FEATURE_COLS
from churn.paths import MODELS_DIR
from churn.training import tracking
from churn.training.compare import build_folds, choose, compare
from churn.training.models import build_models
from churn.training.split import split
from churn.training.threshold import ThresholdResult, choose_threshold
from churn.training.tuning import SEARCH_SPACES, SearchSpace, tune

MODEL_FILE: Final = "model.joblib"
METADATA_FILE: Final = "metadata.json"


def save(
    model: Pipeline, name: str, result: ThresholdResult, mlflow_ids: dict[str, str], folder: Path
) -> None:
    """Save the fitted pipeline, plus the threshold and features needed to use it."""
    joblib.dump(model, folder / MODEL_FILE)
    metadata = {
        "model": name,
        "threshold": result.threshold,
        "features": list(FEATURE_COLS),
        "cv_recall": round(result.recall, 4),
        "cv_precision": round(result.precision, 4),
        **mlflow_ids,
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def find_threshold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> ThresholdResult:
    """Choose the threshold from out-of-fold probabilities, never from fitted data."""
    probabilities = cross_val_predict(model, X, y, cv=build_folds(), method="predict_proba")[:, 1]
    return choose_threshold(y, probabilities)


def main(spaces: Mapping[str, SearchSpace] = SEARCH_SPACES) -> None:
    df = clean(load_raw())
    validate(df)
    data = split(df)
    X, y = data.X_train, data.y_train
    tracking.start_tracking()

    models = build_models()
    thresholds: dict[str, ThresholdResult] = {}
    run_ids: dict[str, str] = {}
    rows = []
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tag("kind", "model")
            if name in spaces:
                tuned = tune(model, spaces[name], X, y)
                models[name] = tuned.model
                tracking.log_tuning(name, tuned)
            scores = compare({name: models[name]}, X, y)
            thresholds[name] = find_threshold(models[name], X, y)
            tracking.log_scores(scores.iloc[0], thresholds[name])
            run_ids[name] = run.info.run_id
            rows.append(scores)

    results = pd.concat(rows)
    results["threshold"] = [thresholds[name].threshold for name in results.index]
    results["cost"] = [thresholds[name].cost for name in results.index]
    print(f"\n{results.round(3).to_string()}")

    name = choose(results)
    chosen = thresholds[name]
    print(f"\nChosen: {name}")
    print(
        f"Threshold {chosen.threshold:.2f}: caught {chosen.caught}, missed {chosen.missed}, "
        f"wasted {chosen.wasted} | recall {chosen.recall:.0%}, precision {chosen.precision:.0%}"
    )

    model = models[name].fit(X, y)
    with mlflow.start_run(run_id=run_ids[name]):
        version = tracking.register_champion(model, X, chosen.threshold)
    mlflow_ids = {"mlflow_run_id": run_ids[name], "mlflow_model_version": version}
    save(model, name, chosen, mlflow_ids, MODELS_DIR)
    print(f"\nSaved to {MODELS_DIR} and registered in MLflow as version {version}")


if __name__ == "__main__":
    main()
