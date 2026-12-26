import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from churn.paths import METADATA_FILE


def test_describes_the_loaded_model(client: TestClient) -> None:
    body = client.get("/api/v1/model").json()

    assert body["name"] == "logistic_regression"
    assert body["version"] == "7"
    assert body["test_scores"] == {
        "avg_precision": 0.6,
        "roc_auc": 0.8,
        "recall": 0.9,
        "precision": 0.4,
    }


def test_scores_are_null_before_evaluation(
    model_dir: Path, tmp_path: Path, settings: Settings
) -> None:
    folder = shutil.copytree(model_dir, tmp_path / "model")
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    kept = {key: value for key, value in metadata.items() if not key.startswith("test_")}
    (folder / METADATA_FILE).write_text(json.dumps(kept), encoding="utf-8")

    app = create_app(settings.model_copy(update={"model_dir": folder}))
    with TestClient(app) as client:
        assert client.get("/api/v1/model").json()["test_scores"] is None
