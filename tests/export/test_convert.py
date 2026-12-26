from pathlib import Path

import pytest

from churn.data.clean import clean
from churn.export import benchmark, convert
from churn.features.columns import FEATURE_COLS
from churn.paths import ONNX_FILE
from churn.training.models import build_models
from churn.training.split import split
from tests.factories import make_raw, make_training_raw


@pytest.mark.parametrize("name", list(build_models()))
def test_every_model_converts_with_the_same_predictions(name: str) -> None:
    """Whichever model wins next time, the API must be able to serve it."""
    data = split(clean(make_training_raw(400)))
    pipeline = build_models()[name].fit(data.X_train, data.y_train)

    model = convert.convert(pipeline, data.X_train)

    assert convert.max_difference(pipeline, model, data.X_test) < convert.MAX_DIFFERENCE


def test_mismatch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    data = split(clean(make_training_raw()))
    pipeline = build_models()["logistic_regression"].fit(data.X_train, data.y_train)
    monkeypatch.setattr(convert, "MAX_DIFFERENCE", -1.0)

    with pytest.raises(convert.ExportError, match="differ"):
        convert.convert(pipeline, data.X_train)


def test_unknown_category_is_an_error_not_a_guess(model_dir: Path) -> None:
    model = (model_dir / ONNX_FILE).read_bytes()
    customer = clean(make_raw({"Contract": "Weekly"}))[list(FEATURE_COLS)]

    with pytest.raises(Exception, match="Unknown Category"):
        convert.predict_onnx(model, customer)


def test_commands_run(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for module in (convert, benchmark):
        monkeypatch.setattr(module, "MODELS_DIR", model_dir)
        monkeypatch.setattr(module, "load_raw", make_training_raw)

    convert.main()
    benchmark.main()

    output = capsys.readouterr().out
    assert "Largest difference" in output
    assert "times_faster" in output
