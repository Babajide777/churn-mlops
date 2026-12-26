"""Cross-cutting behaviour: request IDs, error envelope, body limit, docs and CORS."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_request_id_is_generated_or_reused(client: TestClient) -> None:
    generated = client.get("/health").headers["X-Request-ID"]
    reused = client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"]
    replaced = client.get("/health", headers={"X-Request-ID": "bad id<x>"}).headers["X-Request-ID"]

    assert len(generated) == 32
    assert reused == "abc-123"
    assert len(replaced) == 32


def test_unknown_route_uses_the_error_envelope(client: TestClient) -> None:
    response = client.get("/nothing-here")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_unexpected_errors_do_not_leak_details(settings: Settings) -> None:
    app = create_app(settings)

    @app.get("/_boom")
    def boom() -> None:
        raise RuntimeError("kaboom")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/_boom")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "kaboom" not in response.text


@pytest.mark.parametrize("chunked", [False, True])
def test_oversized_body_is_refused(settings: Settings, chunked: bool) -> None:
    def chunks() -> Iterator[bytes]:
        yield b"x" * 60
        yield b"x" * 60

    app = create_app(settings.model_copy(update={"max_request_body_bytes": 100}))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/predictions",
            content=chunks() if chunked else b"x" * 120,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_docs_are_off_in_production(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"environment": "production"}))
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_cors_allows_only_listed_origins(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"cors_origins": ["https://ok.example"]}))
    with TestClient(app) as client:
        allowed = client.get("/health", headers={"Origin": "https://ok.example"})
        blocked = client.get("/health", headers={"Origin": "https://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "https://ok.example"
    assert "access-control-allow-origin" not in blocked.headers
