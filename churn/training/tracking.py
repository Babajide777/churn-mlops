"""Record experiments in MLflow.

Runs go to a local SQLite file by default. Set MLFLOW_TRACKING_URI to use a server instead.
"""

import logging
import os
from typing import Final

import mlflow
import mlflow.onnx
import onnx
import pandas as pd
from mlflow.tracking import MlflowClient

from churn.paths import PROJECT_ROOT
from churn.training.threshold import ThresholdResult
from churn.training.tuning import TuningResult

logging.getLogger("mlflow").setLevel(logging.WARNING)

EXPERIMENT: Final = "churn"
REGISTERED_MODEL: Final = "churn"
CHALLENGER: Final = "challenger"  # the newest trained version
CHAMPION: Final = "champion"  # the version to deploy; only promote.py moves this


def start_tracking() -> None:
    """Point MLflow at the tracking store and select the experiment."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)
    else:
        mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            mlflow.create_experiment(EXPERIMENT, (PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def log_tuning(name: str, tuned: TuningResult) -> None:
    """Record every combination tried as a child of the current run."""
    mlflow.log_params(tuned.params)
    for number, trial in enumerate(tuned.trials, start=1):
        with mlflow.start_run(run_name=f"{name}-{number:02d}", nested=True):
            mlflow.set_tag("kind", "trial")
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_avg_precision", trial.avg_precision)


def log_scores(scores: pd.Series, threshold: ThresholdResult) -> None:
    """Record cross-validated scores and what the chosen threshold achieves."""
    mlflow.log_metrics({f"cv_{metric}": float(value) for metric, value in scores.items()})
    mlflow.log_metrics(
        {
            "threshold": threshold.threshold,
            "cv_recall": threshold.recall,
            "cv_precision": threshold.precision,
            "cv_cost": threshold.cost,
        }
    )


def register_challenger(model: bytes, threshold: float) -> str:
    """Save the ONNX model in the current run and mark it as waiting for promotion.

    The registry holds the same file the API serves. It also works for every kind of model:
    MLflow's scikit-learn format refuses to save tree models unless each type is trusted by hand.
    """
    info = mlflow.onnx.log_model(
        onnx.load_from_string(model), name="model", registered_model_name=REGISTERED_MODEL
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_model_version_tag(REGISTERED_MODEL, version, "threshold", f"{threshold:.2f}")
    client.set_registered_model_alias(REGISTERED_MODEL, CHALLENGER, version)
    return version


def log_test_scores(run_id: str, scores: dict[str, float]) -> None:
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(scores)


def mark_champion(version: str) -> None:
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL, CHAMPION, version)
