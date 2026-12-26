"""Turn cleaned customers into numbers a model can use."""

from typing import Final

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data.schema import ALLOWED_VALUES, INTERNET_ADD_ON_COLS

SCALED_COLS: Final = ("tenure", "MonthlyCharges")
ONE_HOT_COLS: Final = (
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *INTERNET_ADD_ON_COLS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

# Left out on purpose:
# - customerID identifies a customer rather than describing one
# - TotalCharges is almost exactly tenure x MonthlyCharges
# - gender and SeniorCitizen are sex and age. Dropping them didn't lower the
#   cross-validated score, so there's no reason to treat customers differently on them
FEATURE_COLS: Final = (*SCALED_COLS, *ONE_HOT_COLS)


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted preprocessor. Fit it on training data only, inside a Pipeline.

    Categories come from the schema, so the output columns never depend on which customers
    are in the training data. An unknown category raises an error instead of being guessed.
    """
    one_hot = OneHotEncoder(
        categories=[sorted(ALLOWED_VALUES[col]) for col in ONE_HOT_COLS],
        drop="if_binary",  # Yes/No needs one column, not two
        handle_unknown="error",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("scale", StandardScaler(), list(SCALED_COLS)),
            ("one_hot", one_hot, list(ONE_HOT_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
