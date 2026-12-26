"""Read the raw dataset from disk."""

from pathlib import Path
from typing import Final

import pandas as pd

from churn.data.schema import REQUIRED_COLS
from churn.paths import RAW_DATA_DIR

RAW_DATA_FILE: Final = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_raw(path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Return the raw data exactly as stored, with no cleaning.

    Raises:
        FileNotFoundError: the file isn't there.
        ValueError: the file is missing one or more required columns.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No dataset at {path}. Download the CSV and put it there.")

    df = pd.read_csv(path)

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return df
