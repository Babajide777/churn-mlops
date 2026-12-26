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


def make_training_raw(n: int = 120) -> pd.DataFrame:
    """Build customers with a learnable pattern: new monthly customers churn, others mostly stay."""
    customers: list[dict[str, object]] = []
    for i in range(n):
        at_risk = i % 3 == 0
        churned = at_risk != (i % 10 == 0)  # a few exceptions, so the pattern isn't perfect
        customers.append(
            {
                "tenure": 1 + i % 6 if at_risk else 24 + i % 40,
                "Contract": "Month-to-month" if at_risk else "Two year",
                "MonthlyCharges": 40.0 + i % 50,
                "Churn": "Yes" if churned else "No",
            }
        )
    return make_raw(*customers)


def make_payload(**changes: object) -> dict[str, object]:
    """One valid customer as the API expects it."""
    customer: dict[str, object] = {
        "tenure": 2,
        "monthly_charges": 85.5,
        "partner": False,
        "dependents": False,
        "phone_service": True,
        "multiple_lines": False,
        "internet_service": "Fiber optic",
        "online_security": False,
        "online_backup": False,
        "device_protection": False,
        "tech_support": False,
        "streaming_tv": True,
        "streaming_movies": True,
        "contract": "Month-to-month",
        "paperless_billing": True,
        "payment_method": "Electronic check",
    }
    return customer | changes
