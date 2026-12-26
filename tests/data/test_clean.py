import pandas as pd
import pytest

from churn.data.clean import clean
from churn.data.schema import INTERNET_ADD_ON_COLS
from tests.factories import make_raw


def test_total_charges_becomes_a_number() -> None:
    cleaned = clean(make_raw({"TotalCharges": "1889.5"}))

    assert cleaned["TotalCharges"].dtype == "float64"
    assert cleaned.loc[0, "TotalCharges"] == 1889.5


@pytest.mark.parametrize("blank", ["", " ", None])
def test_blank_total_charges_is_zero_for_a_new_customer(blank: str | None) -> None:
    cleaned = clean(make_raw({"tenure": 0, "TotalCharges": blank}, {}))

    assert cleaned["TotalCharges"].tolist() == [0.0, 600.0]


@pytest.mark.parametrize(
    ("tenure", "value"),
    [
        pytest.param(5, " ", id="blank-for-an-existing-customer"),
        pytest.param(0, "abc", id="unreadable-for-a-new-customer"),
    ],
)
def test_unexplained_total_charges_stays_missing(tenure: int, value: str) -> None:
    cleaned = clean(make_raw({"tenure": tenure, "TotalCharges": value}))

    assert cleaned["TotalCharges"].isna().all()


@pytest.mark.parametrize("column", INTERNET_ADD_ON_COLS)
def test_no_internet_service_becomes_no(column: str) -> None:
    cleaned = clean(make_raw({column: "No internet service"}, {column: "Yes"}))

    assert cleaned[column].tolist() == ["No", "Yes"]


def test_no_phone_service_becomes_no() -> None:
    cleaned = clean(make_raw({"MultipleLines": "No phone service"}, {"MultipleLines": "Yes"}))

    assert cleaned["MultipleLines"].tolist() == ["No", "Yes"]


def test_input_is_not_changed() -> None:
    raw = make_raw({"tenure": 0, "TotalCharges": " ", "TechSupport": "No internet service"})
    before = raw.copy()

    clean(raw)

    pd.testing.assert_frame_equal(raw, before)


def test_cleaning_twice_changes_nothing() -> None:
    once = clean(make_raw({"tenure": 0, "TotalCharges": " "}, {}))

    pd.testing.assert_frame_equal(clean(once), once)


def test_works_without_the_id_and_target() -> None:
    """The API will clean customers whose outcome isn't known yet."""
    customer = make_raw({"tenure": 0, "TotalCharges": ""}).drop(columns=["customerID", "Churn"])

    assert clean(customer).loc[0, "TotalCharges"] == 0.0
