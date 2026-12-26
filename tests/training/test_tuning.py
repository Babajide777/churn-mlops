import pytest

from churn.data.clean import clean
from churn.training.models import build_models
from churn.training.split import split
from churn.training.tuning import SEARCH_SPACES, SearchSpace, tune
from tests.factories import make_training_raw


def test_every_real_model_has_a_search_space() -> None:
    assert set(SEARCH_SPACES) == set(build_models()) - {"dummy"}


@pytest.mark.parametrize("name", list(SEARCH_SPACES))
def test_settings_exist_on_the_model(name: str) -> None:
    assert set(SEARCH_SPACES[name].settings) <= set(build_models()[name].get_params())


def test_best_trial_wins() -> None:
    data = split(clean(make_training_raw()))
    space = SearchSpace({"model__alpha": [1.0, 1e9]}, tries=2)

    result = tune(build_models()["logistic_regression"], space, data.X_train, data.y_train)

    best = max(result.trials, key=lambda trial: trial.avg_precision)
    assert len(result.trials) == 2
    assert result.params == best.params
    assert result.model.get_params()["model__alpha"] == best.params["alpha"]
