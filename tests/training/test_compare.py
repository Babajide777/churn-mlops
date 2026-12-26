import pandas as pd
import pytest

from churn.data.clean import clean
from churn.training.compare import choose, compare
from churn.training.models import build_models
from churn.training.split import split
from tests.factories import make_training_raw


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        pytest.param([0.26, 0.660, 0.665], "simple", id="lead-within-the-error-goes-to-simpler"),
        pytest.param([0.26, 0.600, 0.665], "complex", id="clear-lead-wins"),
        pytest.param([0.26, 0.665, 0.600], "simple", id="simpler-model-is-best"),
    ],
)
def test_choose(scores: list[float], expected: str) -> None:
    results = pd.DataFrame(
        {"avg_precision": scores, "std_error": 0.01}, index=["dummy", "simple", "complex"]
    )

    assert choose(results) == expected


def test_real_models_beat_the_dummy() -> None:
    data = split(clean(make_training_raw()))
    models = build_models()
    fast = {name: models[name] for name in ("dummy", "logistic_regression")}

    results = compare(fast, data.X_train, data.y_train)

    scores = results["avg_precision"]
    assert scores["logistic_regression"] > scores["dummy"] + 0.2


@pytest.mark.parametrize("name", list(build_models()))
def test_every_model_returns_probabilities(name: str) -> None:
    data = split(clean(make_training_raw()))

    model = build_models()[name].fit(data.X_train, data.y_train)

    probabilities = model.predict_proba(data.X_test)
    assert probabilities.shape == (len(data.X_test), 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
