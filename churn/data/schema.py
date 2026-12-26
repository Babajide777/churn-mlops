"""Column names and allowed values for the Telco churn dataset."""

from typing import Final

ID_COL: Final = "customerID"
TARGET_COL: Final = "Churn"

NUMERIC_COLS: Final = ("tenure", "MonthlyCharges", "TotalCharges")

# Add-ons that need an internet connection.
INTERNET_ADD_ON_COLS: Final = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

_YES_NO: Final = frozenset({"Yes", "No"})

# Every category that may appear after cleaning. Anything else fails validation.
ALLOWED_VALUES: Final[dict[str, frozenset[str | int]]] = {
    "gender": frozenset({"Female", "Male"}),
    "SeniorCitizen": frozenset({0, 1}),
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": _YES_NO,
    "InternetService": frozenset({"DSL", "Fiber optic", "No"}),
    **dict.fromkeys(INTERNET_ADD_ON_COLS, _YES_NO),
    "Contract": frozenset({"Month-to-month", "One year", "Two year"}),
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": frozenset(
        {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        }
    ),
    TARGET_COL: _YES_NO,
}

REQUIRED_COLS: Final = (ID_COL, *NUMERIC_COLS, *ALLOWED_VALUES)
