"""Project folders, resolved from the repository root rather than the working directory."""

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final = Path(__file__).resolve().parent.parent

DATA_DIR: Final = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final = DATA_DIR / "processed"

PREDICTIONS_DIR: Final = DATA_DIR / "predictions"  # what the API has predicted

MODELS_DIR: Final = PROJECT_ROOT / "models"  # the champion, which the API serves
CANDIDATE_DIR: Final = MODELS_DIR / "candidate"  # the newest trained model, not live yet
MODEL_FILE: Final = "model.joblib"  # for training and evaluation
ONNX_FILE: Final = "model.onnx"  # for the API
METADATA_FILE: Final = "metadata.json"
REFERENCE_FILE: Final = "reference.json"  # what the training customers looked like
