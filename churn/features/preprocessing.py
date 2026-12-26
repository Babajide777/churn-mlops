"""Turn cleaned customers into numbers a model can use."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data.schema import ALLOWED_VALUES
from churn.features.columns import ONE_HOT_COLS, SCALED_COLS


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
