from pathlib import Path

import pytest

from churn.training import promote, tracking, train
from tests.factories import make_training_raw


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Train on made-up customers, keeping models and MLflow runs in a temporary folder."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    for module in (train, promote):
        monkeypatch.setattr(module, "load_raw", make_training_raw)
        monkeypatch.setattr(module, "CANDIDATE_DIR", tmp_path / "candidate")
    monkeypatch.setattr(promote, "MODELS_DIR", tmp_path)
    return tmp_path
