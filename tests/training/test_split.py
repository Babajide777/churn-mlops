import pandas as pd
import pytest

from churn.data.clean import clean
from churn.features.preprocessing import FEATURE_COLS
from churn.training.split import split
from tests.factories import make_training_raw


def test_split_is_80_20_with_no_shared_customers() -> None:
    data = split(clean(make_training_raw(100)))

    assert (len(data.X_train), len(data.X_test)) == (80, 20)
    assert set(data.X_train.index).isdisjoint(data.X_test.index)


def test_both_parts_have_the_same_churn_rate() -> None:
    data = split(clean(make_training_raw(300)))

    assert data.y_train.mean() == pytest.approx(data.y_test.mean(), abs=0.02)


def test_target_is_1_for_churned_and_absent_from_the_features() -> None:
    df = clean(make_training_raw())
    data = split(df)

    assert list(data.X_train) == list(FEATURE_COLS)
    assert data.y_train.eq(1).equals(df.loc[data.y_train.index, "Churn"].eq("Yes"))


def test_split_is_repeatable() -> None:
    df = clean(make_training_raw())

    pd.testing.assert_frame_equal(split(df).X_test, split(df).X_test)
