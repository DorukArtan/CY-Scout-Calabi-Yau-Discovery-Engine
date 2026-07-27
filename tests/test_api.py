import importlib.util

from fastapi.testclient import TestClient

from cy_scout.api.main import app


def test_health_works():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_respects_the_optional_v4_inference_runtime():
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={"matrix": [[3, 0, 1], [0, 3, 1]], "include_explanation": True, "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert "landscape_position" not in body
    assert "landscape_neighbors" not in body
    assert "landscape_familiarity" not in body
    assert "landscape_catalog_match" not in body
    assert "landscape_warning" not in body
    if importlib.util.find_spec("torch") is None:
        assert body["h11"] is None
        assert body["uncertainty"] == {"status": "inference_dependency_error"}
    else:
        assert body["h11"] is not None
        assert body["h21"] is not None
        assert body["euler"] == 2 * (
            body["h11"]["prediction"] - body["h21"]["prediction"]
        )


def test_prediction_schema_does_not_expose_private_landscape_context():
    client = TestClient(app)

    properties = client.get("/openapi.json").json()["components"]["schemas"][
        "PredictionResult"
    ]["properties"]

    assert "landscape_position" not in properties
    assert "landscape_neighbors" not in properties
    assert "landscape_familiarity" not in properties
    assert "landscape_catalog_match" not in properties
    assert "landscape_warning" not in properties
    assert "explanation_source" not in properties
