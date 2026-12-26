"""Hold back a test set before anything is learned from the data."""

from typing import Final, NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.data.schema import TARGET_COL
from churn.features.preprocessing import FEATURE_COLS

TEST_SIZE: Final = 0.2
SEED: Final = 42


class Split(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split(df: pd.DataFrame) -> Split:
    """Split cleaned data 80/20, with the same churn rate in both parts. 1 means churned."""
    X = df[list(FEATURE_COLS)]
    y = df[TARGET_COL].eq("Yes").astype("int64")
    return Split(*train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED))
