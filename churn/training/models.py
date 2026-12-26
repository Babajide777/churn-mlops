"""The models being compared, simplest first."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost.sklearn import XGBClassifier

from churn.features.preprocessing import build_preprocessor
from churn.training.split import SEED


def build_models() -> dict[str, Pipeline]:
    """Return unfitted pipelines. The order matters: ties go to the simpler model.

    Preprocessing is inside each pipeline, so cross-validation refits it on every fold and
    nothing leaks from the part being scored. Settings are sensible defaults, not tuned.
    """
    classifiers = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, n_jobs=-1, random_state=SEED
        ),
    }
    return {
        name: Pipeline([("preprocess", build_preprocessor()), ("model", classifier)])
        for name, classifier in classifiers.items()
    }
