"""Record experiments in MLflow.

Runs go to a local SQLite file by default. Set MLFLOW_TRACKING_URI to use a server instead.
"""

import logging
import os
import warnings
from typing import Final

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from churn.paths import PROJECT_ROOT
from churn.training.threshold import ThresholdResult
from churn.training.tuning import TuningResult

logging.getLogger("mlflow").setLevel(logging.WARNING)

EXPERIMENT: Final = "churn"
REGISTERED_MODEL: Final = "churn"
CHAMPION: Final = "champion"  # the alias that marks the version to deploy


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


def register_champion(model: Pipeline, X: pd.DataFrame, threshold: float) -> str:
    """Save the fitted model in the current run and mark it as the version to deploy."""
    example = X.head(3)
    with warnings.catch_warnings():
        # MLflow warns that whole-number columns can't hold missing values. Ours never do.
        warnings.filterwarnings("ignore", message=".*integer column.*")
        signature = infer_signature(example, model.predict_proba(example))
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=signature,
        pyfunc_predict_fn="predict_proba",
        registered_model_name=REGISTERED_MODEL,
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_model_version_tag(REGISTERED_MODEL, version, "threshold", f"{threshold:.2f}")
    client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION, version)
    return version
