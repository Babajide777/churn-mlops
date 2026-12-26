"""Project folders, resolved from the repository root rather than the working directory."""

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final = Path(__file__).resolve().parent.parent

DATA_DIR: Final = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final = DATA_DIR / "processed"

MODELS_DIR: Final = PROJECT_ROOT / "models"
MODEL_FILE: Final = "model.joblib"  # for training and evaluation
ONNX_FILE: Final = "model.onnx"  # for the API
METADATA_FILE: Final = "metadata.json"
