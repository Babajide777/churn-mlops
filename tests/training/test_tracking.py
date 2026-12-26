from pathlib import Path

import mlflow
import pytest

from churn.training import tracking


def test_server_address_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'server.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    tracking.start_tracking()

    assert mlflow.get_tracking_uri() == uri
