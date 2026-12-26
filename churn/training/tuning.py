"""Search for better settings for each model, using cross-validation on the training data."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from churn.training.compare import build_folds
from churn.training.split import SEED


@dataclass(frozen=True)
class SearchSpace:
    """The settings to try for one model, and how many random combinations to test."""

    settings: Mapping[str, Any]
    tries: int


# uniform(a, b) covers a to a + b. The dummy has nothing to tune, so it isn't listed.
SEARCH_SPACES: Final[Mapping[str, SearchSpace]] = {
    "logistic_regression": SearchSpace(
        {"model__alpha": loguniform(1e-2, 1e3), "model__class_weight": [None, "balanced"]}, tries=40
    ),
    "random_forest": SearchSpace(
        {
            "model__min_samples_leaf": randint(1, 40),
            "model__max_features": uniform(0.1, 0.8),
            "model__max_depth": [4, 6, 8, 12, None],
        },
        tries=25,
    ),
    "xgboost": SearchSpace(
        {
            "model__n_estimators": randint(80, 700),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(1, 7),
            "model__min_child_weight": randint(1, 20),
            "model__subsample": uniform(0.5, 0.5),
            "model__colsample_bytree": uniform(0.4, 0.6),
            "model__reg_lambda": loguniform(0.1, 20),
        },
        tries=60,
    ),
}


@dataclass(frozen=True)
class Trial:
    """One combination of settings and its cross-validated score."""

    params: dict[str, Any]
    avg_precision: float


@dataclass(frozen=True)
class TuningResult:
    """The best settings on an unfitted model, plus everything that was tried."""

    model: Pipeline
    params: dict[str, Any]
    trials: list[Trial]


def tune(model: Pipeline, space: SearchSpace, X: pd.DataFrame, y: pd.Series) -> TuningResult:
    search = RandomizedSearchCV(
        model,
        dict(space.settings),
        n_iter=space.tries,
        scoring="average_precision",
        cv=build_folds(),
        random_state=SEED,
        refit=False,
        n_jobs=-1,
    ).fit(X, y)

    trials = [
        Trial(params=_short_names(params), avg_precision=float(score))
        for params, score in zip(
            search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True
        )
    ]
    return TuningResult(
        model=model.set_params(**search.best_params_),
        params=_short_names(search.best_params_),
        trials=trials,
    )


def _short_names(params: Mapping[str, Any]) -> dict[str, Any]:
    return {name.removeprefix("model__"): value for name, value in params.items()}
