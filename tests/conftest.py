import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from churn.data.clean import clean
from churn.export.convert import convert
from churn.features.columns import FEATURE_COLS
from churn.paths import METADATA_FILE, MODEL_FILE, ONNX_FILE
from churn.training.models import build_models
from churn.training.split import split
from tests.factories import make_training_raw


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real, small model in the format training saves. Tests must not change it."""
    folder = tmp_path_factory.mktemp("model")
    data = split(clean(make_training_raw()))
    model = build_models()["logistic_regression"].fit(data.X_train, data.y_train)
    metadata = {
        "model": "logistic_regression",
        "threshold": 0.3,
        "features": list(FEATURE_COLS),
        "mlflow_run_id": "abc123",
        "mlflow_model_version": "7",
        "test_avg_precision": 0.6,
        "test_roc_auc": 0.8,
        "test_recall": 0.9,
        "test_precision": 0.4,
    }
    joblib.dump(model, folder / MODEL_FILE)
    (folder / ONNX_FILE).write_bytes(convert(model, data.X_train))
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    return folder


@pytest.fixture
def prediction_log_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "predictions"
    folder.mkdir()
    return folder


@pytest.fixture
def settings(model_dir: Path, prediction_log_dir: Path) -> Settings:
    return Settings(
        environment="test",
        log_level="WARNING",
        model_dir=model_dir,
        prediction_log_dir=prediction_log_dir,
        api_key=None,  # whatever the developer has in .env
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def client_without_model(settings: Settings, tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings.model_copy(update={"model_dir": tmp_path}))) as client:
        yield client
