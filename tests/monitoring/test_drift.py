import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.data.clean import clean
from churn.features.columns import FEATURE_COLS
from churn.monitoring import drift, reference
from churn.monitoring.reference import PROBABILITY, Reference, build_reference
from churn.paths import REFERENCE_FILE
from tests.factories import make_payload, make_training_raw


@pytest.fixture
def customers() -> pd.DataFrame:
    X = clean(make_training_raw(1000))[list(FEATURE_COLS)]
    return X.assign(**{PROBABILITY: np.linspace(0, 1, len(X))})


@pytest.fixture
def trained_on(customers: pd.DataFrame) -> Reference:
    return build_reference(customers[list(FEATURE_COLS)], customers[PROBABILITY])


def status(table: pd.DataFrame) -> dict[str, str]:
    return dict(zip(table["feature"], table["status"], strict=True))


def test_same_customers_show_no_drift(customers: pd.DataFrame, trained_on: Reference) -> None:
    table = drift.measure_drift(trained_on, customers)

    assert table["psi"].max() == pytest.approx(0)
    assert set(table["feature"]) == {*FEATURE_COLS, PROBABILITY}
    assert "look like the training data" in drift.advice(table)


def test_only_the_changed_columns_are_reported(
    customers: pd.DataFrame, trained_on: Reference
) -> None:
    recent = customers.assign(MonthlyCharges=500.0, Contract="One year")

    table = drift.measure_drift(trained_on, recent)

    drifted = {name for name, value in status(table).items() if value == "drift"}
    assert drifted == {"MonthlyCharges", "Contract"}
    assert "One year: 0% -> 100%" in table["biggest_change"].tolist()
    assert "MonthlyCharges" in drift.advice(table)


def test_random_variation_at_the_minimum_size_is_not_drift(
    customers: pd.DataFrame, trained_on: Reference
) -> None:
    for seed in range(20):
        sample = customers.sample(drift.MIN_CUSTOMERS, random_state=seed)
        assert "drift" not in status(drift.measure_drift(trained_on, sample)).values()


def test_reference_survives_saving(trained_on: Reference) -> None:
    assert Reference.from_json(trained_on.to_json()) == trained_on


def test_old_predictions_are_ignored(client: TestClient, prediction_log_dir: Path) -> None:
    client.post("/api/v1/predictions", json=make_payload())
    now = datetime.now(UTC)

    assert len(drift.load_predictions(prediction_log_dir, now - timedelta(hours=1))) == 1
    assert drift.load_predictions(prediction_log_dir, now + timedelta(hours=1)).empty


def test_commands_from_api_to_report(
    client: TestClient,
    model_dir: Path,
    prediction_log_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["drift"])
    monkeypatch.setattr(drift, "PREDICTIONS_DIR", prediction_log_dir)
    monkeypatch.setattr(reference, "load_raw", make_training_raw)
    for module in (drift, reference):
        monkeypatch.setattr(module, "MODELS_DIR", model_dir)

    with pytest.raises(SystemExit, match="no reference"):
        drift.main()
    reference.main()
    with pytest.raises(SystemExit, match="Only 0 predictions"):
        drift.main()

    batch = {"customers": [make_payload()] * drift.MIN_CUSTOMERS}
    client.post("/api/v1/predictions/batch", json=batch)
    drift.main()

    assert "DRIFT in" in capsys.readouterr().out
    (model_dir / REFERENCE_FILE).unlink()
