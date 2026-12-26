"""Score the saved model on the test set.

Run it with: uv run python -m churn.training.evaluate

Do this once, after every modelling decision is final. Going back to change the model because
of this score would turn the test set into training data, and the score would stop being honest.
"""

import json

import joblib
import mlflow
from sklearn.metrics import average_precision_score, roc_auc_score

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.validate import validate
from churn.paths import MODELS_DIR
from churn.training import tracking
from churn.training.split import split
from churn.training.threshold import evaluate_threshold
from churn.training.train import METADATA_FILE, MODEL_FILE


def main() -> None:
    metadata_path = MODELS_DIR / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / MODEL_FILE)

    df = clean(load_raw())
    validate(df)
    data = split(df)

    probabilities = model.predict_proba(data.X_test)[:, 1]
    result = evaluate_threshold(data.y_test, probabilities, metadata["threshold"])
    scores = {
        "test_avg_precision": float(average_precision_score(data.y_test, probabilities)),
        "test_roc_auc": float(roc_auc_score(data.y_test, probabilities)),
        "test_recall": result.recall,
        "test_precision": result.precision,
        "test_cost": result.cost,
    }

    tracking.start_tracking()
    with mlflow.start_run(run_id=metadata["mlflow_run_id"]):
        mlflow.log_metrics(scores)
    metadata.update({name: round(score, 4) for name, score in scores.items()})
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"{metadata['model']} on {len(data.y_test):,} customers it has never seen:")
    for name, score in scores.items():
        print(f"  {name:<20}{score:,.3f}")
    print(f"  caught {result.caught}, missed {result.missed}, wasted {result.wasted}")


if __name__ == "__main__":
    main()
