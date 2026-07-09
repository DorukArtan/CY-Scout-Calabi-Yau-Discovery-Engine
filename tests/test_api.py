from fastapi.testclient import TestClient

from cy_scout.api.main import app


def test_health_works():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_works_without_trained_model():
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={"matrix": [[3, 0, 1], [0, 3, 1]], "include_explanation": True, "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["h11"] is None
    assert any("Colab" in warning for warning in body["warnings"])
