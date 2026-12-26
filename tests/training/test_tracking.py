from pathlib import Path

import mlflow
import pytest

from churn.data.clean import clean
from churn.export.convert import convert
from churn.training import tracking
from churn.training.models import build_models
from churn.training.split import split
from tests.factories import make_training_raw


def test_server_address_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'server.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    tracking.start_tracking()

    assert mlflow.get_tracking_uri() == uri


@pytest.mark.usefixtures("workspace")
def test_any_winner_can_be_registered() -> None:
    """Training must not fail at the last step because a different model won."""
    data = split(clean(make_training_raw()))
    tracking.start_tracking()

    versions = []
    for pipeline in build_models().values():
        model = convert(pipeline.fit(data.X_train, data.y_train), data.X_train)
        with mlflow.start_run():
            versions.append(tracking.register_challenger(model, threshold=0.2))

    assert versions == ["1", "2", "3", "4"]
