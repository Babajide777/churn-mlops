"""Which columns the model uses. No heavy imports, so the API can use this without scikit-learn."""

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from churn.data.schema import INTERNET_ADD_ON_COLS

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


def to_onnx_inputs(columns: Mapping[str, Any]) -> dict[str, npt.NDArray[Any]]:
    """Build the inputs the ONNX model expects: one (customers, 1) array per feature.

    Numbers stay 64-bit. With 32-bit numbers, rounding pushes some customers to the other side
    of a tree's split, which changed XGBoost's probabilities by up to 0.14.
    """
    return {
        name: np.asarray(
            columns[name], dtype=np.float64 if name in SCALED_COLS else object
        ).reshape(-1, 1)
        for name in FEATURE_COLS
    }
