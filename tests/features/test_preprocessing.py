import pandas as pd
import pytest

from churn.data.clean import clean
from churn.data.schema import REQUIRED_COLS
from churn.features.columns import FEATURE_COLS
from churn.features.preprocessing import build_preprocessor
from tests.factories import make_raw


def encode(df: pd.DataFrame) -> pd.DataFrame:
    preprocessor = build_preprocessor()
    values = preprocessor.fit_transform(clean(df))
    return pd.DataFrame(values, columns=preprocessor.get_feature_names_out())


def test_only_the_agreed_columns_are_left_out() -> None:
    left_out = set(REQUIRED_COLS) - set(FEATURE_COLS)

    assert left_out == {"customerID", "TotalCharges", "gender", "SeniorCitizen", "Churn"}


def test_numbers_are_scaled_to_mean_0() -> None:
    encoded = encode(make_raw({"tenure": 10}, {"tenure": 20}))

    assert encoded["tenure"].tolist() == [-1.0, 1.0]


def test_yes_no_columns_become_one_column() -> None:
    encoded = encode(make_raw({"Partner": "Yes"}, {"Partner": "No"}))

    assert encoded["Partner_Yes"].tolist() == [1.0, 0.0]
    assert "Partner_No" not in encoded


def test_columns_do_not_depend_on_which_customers_are_present() -> None:
    monthly_only = encode(make_raw({"Contract": "Month-to-month"}))
    two_year_only = encode(make_raw({"Contract": "Two year"}))

    assert list(monthly_only) == list(two_year_only)
    assert "Contract_One year" in monthly_only


def test_unknown_category_is_an_error() -> None:
    preprocessor = build_preprocessor().fit(clean(make_raw({})))

    with pytest.raises(ValueError, match="Weekly"):
        preprocessor.transform(clean(make_raw({"Contract": "Weekly"})))
