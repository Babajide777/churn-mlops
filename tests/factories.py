"""Made-up customers in the raw file's format, so tests never need the real dataset."""

import pandas as pd

_CUSTOMER: dict[str, object] = {
    "customerID": "0000-AAAAA",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 50.0,
    "TotalCharges": "600.0",
    "Churn": "No",
}


def make_raw(*customers: dict[str, object]) -> pd.DataFrame:
    """Build one row per dict of overrides. IDs are unique unless a test sets them."""
    rows = [{**_CUSTOMER, "customerID": f"{i:04d}-AAAAA", **c} for i, c in enumerate(customers)]
    return pd.DataFrame(rows)
