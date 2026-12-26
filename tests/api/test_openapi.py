"""Contract tests: the published OpenAPI spec must describe what the API actually sends."""

from typing import Any, get_args

import pytest

from app.core.config import Settings
from app.main import create_app
from app.schemas.prediction import Contract, Customer, InternetService, PaymentMethod
from app.services.prediction import to_features
from churn.data.schema import ALLOWED_VALUES
from churn.features.columns import FEATURE_COLS
from tests.factories import make_payload

ERROR_REF = "#/components/schemas/ErrorResponse"


@pytest.fixture
def spec(settings: Settings) -> dict[str, Any]:
    return create_app(settings).openapi()


def test_every_v1_error_uses_the_envelope(spec: dict[str, Any]) -> None:
    assert "HTTPValidationError" not in spec["components"]["schemas"]
    for path, operations in spec["paths"].items():
        if not path.startswith("/api/v1"):
            continue
        for operation in operations.values():
            for code, response in operation["responses"].items():
                if int(code) >= 400:
                    assert response["content"]["application/json"]["schema"] == {"$ref": ERROR_REF}


def test_every_v1_route_needs_a_key(spec: dict[str, Any]) -> None:
    for path, operations in spec["paths"].items():
        for operation in operations.values():
            assert ("security" in operation) == path.startswith("/api/v1")


def test_operation_ids_are_readable(spec: dict[str, Any]) -> None:
    ids = {op["operationId"] for ops in spec["paths"].values() for op in ops.values()}

    assert ids == {
        "health-health",
        "health-ready",
        "model-get_model",
        "predictions-predict",
        "predictions-predict_batch",
    }


def test_documented_example_is_valid(spec: dict[str, Any]) -> None:
    Customer.model_validate(spec["components"]["schemas"]["Customer"]["example"])


@pytest.mark.parametrize(
    ("literal", "column"),
    [
        (InternetService, "InternetService"),
        (Contract, "Contract"),
        (PaymentMethod, "PaymentMethod"),
    ],
)
def test_api_categories_match_training(literal: object, column: str) -> None:
    assert set(get_args(literal)) == ALLOWED_VALUES[column]


def test_every_training_feature_is_filled() -> None:
    features = to_features(Customer.model_validate(make_payload()))

    assert set(features) == set(FEATURE_COLS)
    assert None not in features.values()
