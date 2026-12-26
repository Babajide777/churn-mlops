from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_ready_once_the_model_is_loaded(client: TestClient) -> None:
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["checks"] == {"model": "ok"}


def test_alive_but_not_ready_without_a_model(client_without_model: TestClient) -> None:
    ready = client_without_model.get("/ready")

    assert client_without_model.get("/health").status_code == 200
    assert ready.status_code == 503
    assert ready.json()["checks"] == {"model": "fail"}
