import json
from pathlib import Path

import joblib
import pytest

from churn.data.clean import clean
from churn.features.preprocessing import FEATURE_COLS
from churn.training import compare, train
from tests.factories import make_raw, make_training_raw


@pytest.fixture
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run training on made-up customers and save into a temporary folder."""
    monkeypatch.setattr(train, "load_raw", make_training_raw)
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    return tmp_path


def test_saved_model_scores_a_brand_new_customer(models_dir: Path) -> None:
    train.main()

    model = joblib.load(models_dir / train.MODEL_FILE)
    customer = clean(make_raw({"tenure": 0, "TotalCharges": " ", "Contract": "Month-to-month"}))
    probability = model.predict_proba(customer[list(FEATURE_COLS)])[0, 1]
    assert 0 <= probability <= 1


def test_metadata_describes_the_saved_model(models_dir: Path) -> None:
    train.main()

    metadata = json.loads((models_dir / train.METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["model"] != "dummy"
    assert 0 < metadata["threshold"] < 1
    assert metadata["features"] == list(FEATURE_COLS)


def test_compare_command_prints_its_choice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare, "load_raw", make_training_raw)

    compare.main()

    assert "Chosen: " in capsys.readouterr().out
