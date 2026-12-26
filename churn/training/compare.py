"""Compare the models with cross-validation and pick one.

Run it with: uv run python -m churn.training.compare
"""

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.validate import validate
from churn.training.models import build_models
from churn.training.split import SEED, split


def build_folds() -> StratifiedKFold:
    """Return the same five folds every time, so every model faces the same test."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def compare(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Score each model on the same folds. Uses training data only."""
    rows = {}
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=build_folds(), scoring=["average_precision", "roc_auc", "accuracy"]
        )
        rows[name] = {
            "avg_precision": scores["test_average_precision"].mean(),
            "std_error": scores["test_average_precision"].std(ddof=1)
            / build_folds().n_splits ** 0.5,
            "roc_auc": scores["test_roc_auc"].mean(),
            "accuracy": scores["test_accuracy"].mean(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def out_of_fold_probabilities(
    model: Pipeline, X: pd.DataFrame, y: pd.Series
) -> npt.NDArray[np.float64]:
    """Score every training customer with a model that wasn't fitted on them."""
    probabilities: npt.NDArray[np.float64] = cross_val_predict(
        model, X, y, cv=build_folds(), method="predict_proba"
    )[:, 1]
    return probabilities


def choose(results: pd.DataFrame) -> str:
    """Return the simplest model within one standard error of the best score.

    Expects rows ordered from simplest to most complex.
    """
    scores = results["avg_precision"]
    best = int(scores.argmax())
    close_enough = scores >= scores.iloc[best] - results["std_error"].iloc[best]
    return str(results.index[close_enough][0])


def main() -> None:
    df = clean(load_raw())
    validate(df)
    data = split(df)

    results = compare(build_models(), data.X_train, data.y_train)
    print(results.round(3))
    print(f"\nChosen: {choose(results)}")


if __name__ == "__main__":
    main()
