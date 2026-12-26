import pandas as pd
import pytest

from churn.data.clean import clean
from churn.data.validate import DataValidationError, validate
from tests.factories import make_raw


def problems_in(df: pd.DataFrame) -> list[str]:
    with pytest.raises(DataValidationError) as error:
        validate(df)
    return error.value.problems


def test_good_data_passes() -> None:
    validate(clean(make_raw({}, {"tenure": 0, "TotalCharges": " "}, {"Churn": "Yes"})))


@pytest.mark.parametrize(
    ("customer", "problem"),
    [
        ({"gender": None}, "gender: 1 missing values"),
        ({"TotalCharges": " "}, "TotalCharges: 1 missing values"),
        ({"Contract": "Weekly"}, "Contract: unexpected values ['Weekly']"),
        ({"SeniorCitizen": 2}, "SeniorCitizen: unexpected values ['2']"),
        ({"MonthlyCharges": -5.0}, "MonthlyCharges: negative values"),
        ({"MonthlyCharges": "abc"}, "MonthlyCharges: not a number column"),
        ({"tenure": 0}, "TotalCharges: new customers (tenure 0) already have charges"),
    ],
)
def test_broken_rule_is_reported(customer: dict[str, object], problem: str) -> None:
    assert problems_in(clean(make_raw(customer, {}))) == [problem]


def test_duplicate_ids_are_reported() -> None:
    same_id: dict[str, object] = {"customerID": "7590-VHVEG"}

    assert problems_in(clean(make_raw(same_id, same_id))) == ["customerID: 1 duplicates"]


def test_every_problem_is_reported_at_once() -> None:
    df = clean(make_raw({"gender": None, "Contract": "Weekly", "MonthlyCharges": -5.0}))

    with pytest.raises(DataValidationError) as error:
        validate(df)

    assert len(error.value.problems) == 3
    assert all(problem in str(error.value) for problem in error.value.problems)


def test_missing_columns_are_reported() -> None:
    assert problems_in(make_raw({}).drop(columns="tenure")) == ["missing columns: ['tenure']"]


def test_empty_data_is_rejected() -> None:
    assert problems_in(clean(make_raw({})).head(0)) == ["there are no rows"]
