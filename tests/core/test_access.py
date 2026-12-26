"""API key and rate limit."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.core.rate_limit import RateLimiter
from app.main import create_app
from tests.factories import make_payload

KEY = "k" * 40
URL = "/api/v1/predictions"


@pytest.fixture
def protected(settings: Settings) -> Iterator[TestClient]:
    changes = {"api_key": SecretStr(KEY), "rate_limit_per_minute": 3}
    with TestClient(create_app(settings.model_copy(update=changes))) as client:
        yield client


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY + "x"}])
def test_missing_or_wrong_key_is_refused(protected: TestClient, headers: dict[str, str]) -> None:
    response = protected.post(URL, json=make_payload(), headers=headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_right_key_works(protected: TestClient) -> None:
    headers = {"X-API-Key": KEY}

    assert protected.post(URL, json=make_payload(), headers=headers).status_code == 200
    assert protected.get("/api/v1/model", headers=headers).status_code == 200


def test_health_checks_need_no_key(protected: TestClient) -> None:
    assert protected.get("/health").status_code == 200
    assert protected.get("/ready").status_code == 200


def test_too_many_requests(protected: TestClient) -> None:
    for _ in range(10):  # wrong keys must not use up the limit
        protected.get("/api/v1/model")
    headers = {"X-API-Key": KEY}

    codes = [protected.get("/api/v1/model", headers=headers).status_code for _ in range(4)]
    blocked = protected.get("/api/v1/model", headers=headers)

    assert codes == [200, 200, 200, 429]
    assert blocked.json()["error"]["code"] == "too_many_requests"
    assert 0 < int(blocked.headers["Retry-After"]) <= 60


def test_limit_frees_up_after_a_minute() -> None:
    now = 0.0
    limiter = RateLimiter(per_minute=2, clock=lambda: now)

    assert [limiter.seconds_to_wait() for _ in range(3)] == [0, 0, 60]
    now = 45.5
    assert limiter.seconds_to_wait() == 15
    now = 60.0
    assert limiter.seconds_to_wait() == 0


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize("key", [None, "", "  "])
def test_deployed_api_refuses_to_start_without_a_key(environment: str, key: str | None) -> None:
    with pytest.raises(ValidationError, match="API_KEY must be set"):
        Settings.model_validate({"environment": environment, "api_key": key})


def test_short_key_is_refused() -> None:
    with pytest.raises(ValidationError, match="at least 32"):
        Settings.model_validate({"api_key": "short"})


def test_docs_can_be_shown_in_production(settings: Settings) -> None:
    changes = {"environment": "production", "enable_docs": True}
    with TestClient(create_app(settings.model_copy(update=changes))) as client:
        assert client.get("/docs").status_code == 200
