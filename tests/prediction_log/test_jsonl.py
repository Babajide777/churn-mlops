import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from churn.features.columns import FEATURE_COLS
from tests.factories import make_payload

URL = "/api/v1/predictions"


def read_log(folder: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for path in folder.glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_prediction_is_recorded(client: TestClient, prediction_log_dir: Path) -> None:
    body = client.post(URL, json=make_payload()).json()

    [record] = read_log(prediction_log_dir)
    timestamp = datetime.fromisoformat(str(record.pop("timestamp")))
    assert abs((datetime.now(UTC) - timestamp).total_seconds()) < 60
    features = record.pop("features")
    assert isinstance(features, dict)
    assert set(features) == set(FEATURE_COLS)
    assert record == {key: body[key] for key in record}


def test_every_customer_in_a_batch_is_recorded(
    client: TestClient, prediction_log_dir: Path
) -> None:
    body = client.post(f"{URL}/batch", json={"customers": [make_payload()] * 3}).json()

    ids = [prediction["prediction_id"] for prediction in body["predictions"]]
    assert len(set(ids)) == 3
    assert [record["prediction_id"] for record in read_log(prediction_log_dir)] == ids


def test_rejected_requests_are_not_recorded(client: TestClient, prediction_log_dir: Path) -> None:
    client.post(URL, json=make_payload(contract="Weekly"))

    assert read_log(prediction_log_dir) == []


def test_full_disk_or_missing_folder_does_not_break_predictions(
    settings: Settings, tmp_path: Path
) -> None:
    app = create_app(settings.model_copy(update={"prediction_log_dir": tmp_path / "missing"}))
    with TestClient(app) as client:
        assert client.post(URL, json=make_payload()).status_code == 200


def test_logging_can_be_turned_off(settings: Settings, prediction_log_dir: Path) -> None:
    app = create_app(settings.model_copy(update={"prediction_log_dir": None}))
    with TestClient(app) as client:
        assert client.post(URL, json=make_payload()).status_code == 200

    assert read_log(prediction_log_dir) == []
