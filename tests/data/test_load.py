from pathlib import Path

import pandas as pd
import pytest

from churn.data.load import load_raw
from tests.factories import make_raw


def test_returns_the_file_without_cleaning_it(tmp_path: Path) -> None:
    raw = make_raw({"tenure": 0, "TotalCharges": " "}, {"TechSupport": "No internet service"})
    path = tmp_path / "raw.csv"
    raw.to_csv(path, index=False)

    pd.testing.assert_frame_equal(load_raw(path), raw)


def test_missing_file_says_where_it_looked(tmp_path: Path) -> None:
    path = tmp_path / "nothing.csv"

    with pytest.raises(FileNotFoundError, match=r"nothing\.csv"):
        load_raw(path)


def test_missing_columns_are_named(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    make_raw({}).drop(columns=["tenure", "Churn"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"tenure.*Churn"):
        load_raw(path)
