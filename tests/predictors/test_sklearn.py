import json
import shutil
from pathlib import Path

import pytest

from app.predictors import ModelLoadError, SklearnPredictor
from churn.paths import METADATA_FILE, MODEL_FILE


@pytest.fixture
def folder(model_dir: Path, tmp_path: Path) -> Path:
    """A copy that a test can damage."""
    return shutil.copytree(model_dir, tmp_path / "model")


def test_loads_what_training_saved(folder: Path) -> None:
    assert SklearnPredictor.load(folder).metadata.threshold == 0.3


@pytest.mark.parametrize("name", [MODEL_FILE, METADATA_FILE])
def test_missing_file(folder: Path, name: str) -> None:
    (folder / name).unlink()

    with pytest.raises(ModelLoadError, match="Couldn't load"):
        SklearnPredictor.load(folder)


@pytest.mark.parametrize("name", [MODEL_FILE, METADATA_FILE])
def test_damaged_file(folder: Path, name: str) -> None:
    (folder / name).write_bytes(b"not a model")

    with pytest.raises(ModelLoadError, match="Couldn't load"):
        SklearnPredictor.load(folder)


def test_model_trained_on_other_features(folder: Path) -> None:
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    metadata["features"].append("gender")
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ModelLoadError, match="different features"):
        SklearnPredictor.load(folder)
