"""Fix values that are plainly wrong or redundant in the raw data.

Only fixed rules belong here. Anything learned from the data, such as medians, scaling or
encodings, belongs in the Stage 3 pipeline, where it is fitted on the training split only.
"""

import pandas as pd

from churn.data.schema import INTERNET_ADD_ON_COLS


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw data. The input is not changed."""
    df = df.copy()
    df["TotalCharges"] = _parse_total_charges(df)
    return _merge_no_service_categories(df)


def _parse_total_charges(df: pd.DataFrame) -> pd.Series:
    """Convert TotalCharges to a number, with 0 for customers who haven't been billed yet.

    Blanks are filled only when tenure is 0, because that explains them. Any other value
    that can't be parsed stays missing, so validation reports it instead of hiding it.
    """
    total = pd.to_numeric(df["TotalCharges"], errors="coerce").astype("float64")
    is_blank = df["TotalCharges"].isna() | df["TotalCharges"].astype("str").str.strip().eq("")
    return total.mask(is_blank & df["tenure"].eq(0), 0.0)


def _merge_no_service_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Turn "No internet service" and "No phone service" into "No".

    InternetService and PhoneService already say whether the customer has the service.
    """
    add_ons = list(INTERNET_ADD_ON_COLS)
    df[add_ons] = df[add_ons].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    return df
