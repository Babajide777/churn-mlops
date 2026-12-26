import json
from pathlib import Path

import joblib
import mlflow
import pytest
from mlflow.tracking import MlflowClient

from churn.data.clean import clean
from churn.export.convert import predict_onnx
from churn.features.columns import FEATURE_COLS
from churn.paths import METADATA_FILE, MODEL_FILE, ONNX_FILE, REFERENCE_FILE
from churn.training import compare, promote, tracking, train
from churn.training.models import build_models
from churn.training.tuning import SEARCH_SPACES, SearchSpace
from tests.factories import make_raw, make_training_raw

LOGISTIC_ONLY = {
    "logistic_regression": SearchSpace(SEARCH_SPACES["logistic_regression"].settings, tries=2)
}


def alias_version(alias: str) -> str:
    return str(MlflowClient().get_model_version_by_alias(tracking.REGISTERED_MODEL, alias).version)


def test_training_then_promoting(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One slow run through the real commands, checked from every side."""
    models = build_models()
    fast = {name: models[name] for name in ("dummy", "logistic_regression")}
    monkeypatch.setattr(train, "build_models", lambda: fast)
    candidate = workspace / "candidate"

    train.main(LOGISTIC_ONLY)

    # Training doesn't touch the live model.
    assert not (workspace / METADATA_FILE).exists()
    assert alias_version(tracking.CHALLENGER) == "1"

    # The saved file scores a brand-new customer.
    new_customer = clean(make_raw({"tenure": 0, "TotalCharges": " "}))[list(FEATURE_COLS)]
    saved = joblib.load(candidate / MODEL_FILE)
    probability = saved.predict_proba(new_customer)[0, 1]
    assert 0 <= probability <= 1

    # The ONNX copy, which the API uses, gives the same answer.
    onnx_model = (candidate / ONNX_FILE).read_bytes()
    assert predict_onnx(onnx_model, new_customer)[0] == pytest.approx(probability, abs=1e-5)

    # The metadata describes it, and nothing has touched the test set yet.
    metadata = json.loads((candidate / METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["model"] == "logistic_regression"
    assert metadata["features"] == list(FEATURE_COLS)
    assert 0 < metadata["threshold"] < 1
    assert not any(key.startswith("test_") for key in metadata)

    # MLflow holds both models and each combination tried.
    runs = mlflow.search_runs(experiment_names=[tracking.EXPERIMENT], output_format="list")
    kinds = [run.data.tags["kind"] for run in runs]
    assert (kinds.count("model"), kinds.count("trial")) == (2, 2)

    # With no complete live model, the first candidate is promoted.
    (workspace / METADATA_FILE).write_text("{}", encoding="utf-8")
    assert promote.promote() is True
    live = json.loads((workspace / METADATA_FILE).read_text(encoding="utf-8"))
    assert live.items() > {k: v for k, v in metadata.items() if k != "features"}.items()
    assert (workspace / ONNX_FILE).read_bytes() == onnx_model
    assert (workspace / REFERENCE_FILE).is_file()
    assert alias_version(tracking.CHAMPION) == "1"
    logged = mlflow.get_run(metadata["mlflow_run_id"]).data.metrics
    assert logged["test_recall"] == pytest.approx(live["test_recall"], abs=1e-4)

    # The champion in the registry is the file the API serves.
    champion = mlflow.onnx.load_model(f"models:/{tracking.REGISTERED_MODEL}@{tracking.CHAMPION}")
    assert champion.SerializeToString() == onnx_model

    # An identical model isn't an improvement, so it isn't promoted, unless forced.
    train.main(LOGISTIC_ONLY)
    assert promote.promote() is False
    assert alias_version(tracking.CHAMPION) == "1"
    assert promote.promote(force=True) is True
    assert alias_version(tracking.CHAMPION) == "2"


def test_compare_command_prints_its_choice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare, "load_raw", make_training_raw)

    compare.main()

    assert "Chosen: " in capsys.readouterr().out
