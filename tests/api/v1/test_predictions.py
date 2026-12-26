import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.schemas.prediction import MAX_BATCH_SIZE
from churn.data.clean import clean
from churn.features.columns import FEATURE_COLS
from churn.paths import MODEL_FILE
from tests.factories import make_payload, make_raw

URL = "/api/v1/predictions"
SAFE = {"tenure": 60, "contract": "Two year"}


def test_prediction_says_what_produced_it(client: TestClient) -> None:
    response = client.post(URL, json=make_payload())

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "prediction_id",
        "churn_probability",
        "flagged",
        "threshold",
        "model_version",
    }
    assert (body["threshold"], body["model_version"]) == (0.3, "7")


def test_risky_customer_is_flagged_and_loyal_one_is_not(client: TestClient) -> None:
    risky = client.post(URL, json=make_payload()).json()
    loyal = client.post(URL, json=make_payload(**SAFE)).json()

    assert risky["churn_probability"] >= 0.3 > loyal["churn_probability"]
    assert (risky["flagged"], loyal["flagged"]) == (True, False)


def test_api_scores_match_the_training_pipeline(client: TestClient, model_dir: Path) -> None:
    """The same customer, once in the raw file's format and once in the API's."""
    raw = make_raw(
        {
            "tenure": 0,
            "TotalCharges": " ",
            "MonthlyCharges": 20.25,
            "InternetService": "No",
            "MultipleLines": "Yes",
            "PaymentMethod": "Credit card (automatic)",
            "Dependents": "Yes",
        }
        | dict.fromkeys(
            [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ],
            "No internet service",
        )
    )
    payload = make_payload(
        tenure=0,
        monthly_charges=20.25,
        partner=True,
        dependents=True,
        multiple_lines=True,
        internet_service="No",
        streaming_tv=False,
        streaming_movies=False,
        contract="One year",
        payment_method="Credit card (automatic)",
    )
    pipeline = joblib.load(model_dir / MODEL_FILE)
    expected = pipeline.predict_proba(clean(raw)[list(FEATURE_COLS)])[0, 1]

    assert client.post(URL, json=payload).json()["churn_probability"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        pytest.param({"contract": "Weekly"}, "contract", id="unknown-category"),
        pytest.param({"tenure": -1}, "tenure", id="negative"),
        pytest.param({"tenure": "12"}, "tenure", id="number-as-text"),
        pytest.param({"partner": "Yes"}, "partner", id="yes-instead-of-true"),
        pytest.param({"gender": "Female"}, "gender", id="field-we-do-not-accept"),
        pytest.param({"internet_service": None}, "internet_service", id="null"),
    ],
)
def test_bad_field_is_named_in_a_422(
    client: TestClient, changes: dict[str, object], field: str
) -> None:
    response = client.post(URL, json=make_payload(**changes))

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert [detail["loc"] for detail in error["details"]] == [["body", field]]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"phone_service": False, "multiple_lines": True}, "multiple_lines can't be true"),
        ({"internet_service": "No"}, "streaming_tv, streaming_movies can't be true"),
    ],
)
def test_contradictions_are_rejected(
    client: TestClient, changes: dict[str, object], message: str
) -> None:
    response = client.post(URL, json=make_payload(**changes))

    assert response.status_code == 422
    assert message in response.json()["error"]["details"][0]["msg"]


def test_missing_field_is_rejected(client: TestClient) -> None:
    payload = make_payload()
    del payload["tenure"]

    assert client.post(URL, json=payload).status_code == 422


def test_not_a_number_is_rejected(client: TestClient) -> None:
    body = json.dumps(make_payload(monthly_charges=float("nan")))  # Python writes a bare NaN

    response = client.post(URL, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["loc"] == ["body", "monthly_charges"]


def test_body_must_be_json(client: TestClient) -> None:
    response = client.post(URL, content="hello", headers={"Content-Type": "text/plain"})

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_batch_keeps_the_order_and_matches_single_predictions(client: TestClient) -> None:
    customers = [make_payload(), make_payload(**SAFE), make_payload(tenure=20)]

    batch = client.post(f"{URL}/batch", json={"customers": customers}).json()

    singles = [client.post(URL, json=customer).json() for customer in customers]
    assert [p["churn_probability"] for p in batch["predictions"]] == pytest.approx(
        [single["churn_probability"] for single in singles]
    )
    assert (batch["threshold"], batch["model_version"]) == (0.3, "7")


def test_batch_error_says_which_customer(client: TestClient) -> None:
    customers = [make_payload(), make_payload(contract="Weekly")]

    response = client.post(f"{URL}/batch", json={"customers": customers})

    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["loc"] == ["body", "customers", 1, "contract"]


@pytest.mark.parametrize(
    ("size", "status"), [(0, 422), (MAX_BATCH_SIZE, 200), (MAX_BATCH_SIZE + 1, 422)]
)
def test_batch_size_limits(client: TestClient, size: int, status: int) -> None:
    response = client.post(f"{URL}/batch", json={"customers": [make_payload()] * size})

    assert response.status_code == status


@pytest.mark.parametrize(
    ("path", "body"), [(URL, make_payload()), (f"{URL}/batch", {"customers": [make_payload()]})]
)
def test_503_without_a_model(
    client_without_model: TestClient, path: str, body: dict[str, object]
) -> None:
    response = client_without_model.post(path, json=body)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
