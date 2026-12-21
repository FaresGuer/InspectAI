"""Exercise the actual ASGI application without external dependencies."""

import pytest
from fastapi.testclient import TestClient

from inspectai_backend.main import create_app


def test_health() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/health", "/api/v1/unknown"])
def test_unknown_route(path: str) -> None:
    with TestClient(create_app()) as client:
        response = client.get(path)

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_health_rejects_post() -> None:
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/health")

    assert response.status_code == 405
    assert response.json() == {"detail": "Method Not Allowed"}


def test_openapi_contract() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert set(schema["paths"]) == {
        "/api/v1/health",
        "/api/v1/models",
        "/api/v1/visual-review",
        "/api/v1/inspections/auto",
        "/api/v1/inspections",
        "/api/v1/inspections/{inspection_id}",
        "/api/v1/inspections/{inspection_id}/files/{kind}",
        "/api/v1/inspections/{inspection_id}/report",
        "/api/v1/documents",
        "/api/v1/documents/{document_id}",
        "/api/v1/copilot/chat",
        "/api/v1/analytics/summary",
        "/api/v1/analytics/activity",
    }
    assert (
        schema["components"]["schemas"]["HealthResponse"]["properties"]["status"][
            "const"
        ]
        == "ok"
    )
