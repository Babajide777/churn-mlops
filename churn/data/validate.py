"""Check that cleaned data follows the rules found during exploration."""

import pandas as pd
from pandas.api.types import is_numeric_dtype

from churn.data.schema import ALLOWED_VALUES, ID_COL, NUMERIC_COLS, REQUIRED_COLS


class DataValidationError(ValueError):
    """The data broke one or more rules. `problems` lists all of them."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Data validation failed:\n" + "\n".join(f"- {p}" for p in problems))


def validate(df: pd.DataFrame) -> None:
    """Raise DataValidationError listing every broken rule. Expects the output of `clean`."""
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise DataValidationError([f"missing columns: {missing}"])
    if df.empty:
        raise DataValidationError(["there are no rows"])

    problems = [
        *_check_missing_values(df),
        *_check_ids(df),
        *_check_categories(df),
        *_check_numbers(df),
    ]
    if problems:
        raise DataValidationError(problems)


def _check_missing_values(df: pd.DataFrame) -> list[str]:
    counts = df[list(REQUIRED_COLS)].isna().sum()
    return [f"{col}: {n} missing values" for col, n in counts.items() if n > 0]


def _check_ids(df: pd.DataFrame) -> list[str]:
    duplicates = int(df[ID_COL].duplicated().sum())
    return [f"{ID_COL}: {duplicates} duplicates"] if duplicates else []


def _check_categories(df: pd.DataFrame) -> list[str]:
    problems = []
    for col, allowed in ALLOWED_VALUES.items():
        unexpected = set(df[col].dropna().unique()) - allowed
        if unexpected:
            problems.append(f"{col}: unexpected values {sorted(map(str, unexpected))}")
    return problems


def _check_numbers(df: pd.DataFrame) -> list[str]:
    not_numeric = [col for col in NUMERIC_COLS if not is_numeric_dtype(df[col])]
    if not_numeric:
        return [f"{col}: not a number column" for col in not_numeric]

    problems = [f"{col}: negative values" for col in NUMERIC_COLS if df[col].lt(0).any()]
    if (df["tenure"].eq(0) & df["TotalCharges"].gt(0)).any():
        problems.append("TotalCharges: new customers (tenure 0) already have charges")
    return problems
