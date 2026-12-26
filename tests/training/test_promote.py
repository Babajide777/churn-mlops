import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from churn.data.clean import clean
from churn.features.columns import FEATURE_COLS
from churn.paths import METADATA_FILE, MODEL_FILE
from churn.training import promote
from churn.training.evaluate import IncompatibleModelError, evaluate
from churn.training.models import build_models
from churn.training.split import split
from tests.factories import make_training_raw


def test_win_rate() -> None:
    rng = np.random.default_rng(0)
    champion = rng.choice([0.0, 1.0, 5.0], size=1000).astype(np.float64)

    assert promote.win_rate(champion * 0.5, champion) == 1.0
    assert promote.win_rate(champion * 2, champion) == 0.0
    assert promote.win_rate(champion, champion) == 0.0  # a tie isn't a win


def test_one_lucky_customer_is_not_enough() -> None:
    champion = np.zeros(1000)
    champion[0] = 1.0

    assert promote.win_rate(np.zeros(1000), champion) < promote.MIN_CONFIDENCE


def save_model(folder: Path, name: str, threshold: float, features: list[str]) -> None:
    data = split(clean(make_training_raw(400)))
    folder.mkdir(exist_ok=True)
    joblib.dump(build_models()[name].fit(data.X_train, data.y_train), folder / MODEL_FILE)
    metadata = {
        "model": name,
        "threshold": threshold,
        "features": features,
        "mlflow_run_id": "run",
        "mlflow_model_version": "1",
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")


def test_worse_model_never_replaces_the_live_one(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(promote, "load_raw", lambda: make_training_raw(400))
    save_model(workspace, "logistic_regression", 0.3, list(FEATURE_COLS))
    save_model(workspace / "candidate", "dummy", 0.9, list(FEATURE_COLS))  # flags nobody
    before = (workspace / MODEL_FILE).read_bytes()

    assert promote.promote() is False

    assert (workspace / MODEL_FILE).read_bytes() == before
    assert "Kept the live model" in capsys.readouterr().out


def test_costs_add_up_to_the_threshold_cost(tmp_path: Path) -> None:
    save_model(tmp_path, "logistic_regression", 0.3, list(FEATURE_COLS))

    evaluation = evaluate(tmp_path, split(clean(make_training_raw(400))))

    assert evaluation.costs.sum() == evaluation.result.cost


def test_model_with_other_features_is_refused(tmp_path: Path) -> None:
    save_model(tmp_path, "logistic_regression", 0.3, ["tenure"])

    with pytest.raises(IncompatibleModelError):
        evaluate(tmp_path, split(clean(make_training_raw(400))))


@pytest.mark.usefixtures("workspace")
def test_nothing_to_promote() -> None:
    with pytest.raises(SystemExit, match="no candidate"):
        promote.promote()
