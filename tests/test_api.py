"""API integration tests using an isolated SQLite test database."""

import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest

# Configure the database before importing the application modules.
TEST_DB = Path(tempfile.gettempdir()) / f"iris_api_test_{uuid4().hex}.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # Entering TestClient runs FastAPI lifespan hooks, including table creation.
    with TestClient(app) as test_client:
        yield test_client
    TEST_DB.unlink(missing_ok=True)


def _payload(sepal_length, sepal_width, petal_length, petal_width):
    return {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }


def test_predict_returns_species_and_persists_record(client):
    response = client.post("/predict", json=_payload(5.1, 3.5, 1.4, 0.2))

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "setosa"
    assert isinstance(body["inference_id"], int)

    history = client.get("/predictions?limit=5")
    assert history.status_code == 200
    saved_record = next(
        row for row in history.json() if row["id"] == body["inference_id"]
    )
    assert saved_record["predicted_species"] == "setosa"
    assert saved_record["sepal_length"] == 5.1


def test_predict_supports_all_three_iris_classes(client):
    samples = [
        (_payload(6.0, 2.9, 4.5, 1.5), "versicolor"),
        (_payload(6.5, 3.0, 5.8, 2.2), "virginica"),
    ]
    for payload, expected_species in samples:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["prediction"] == expected_species


def test_predict_rejects_invalid_measurements(client):
    response = client.post(
        "/predict",
        json=_payload(-1, 3.5, 1.4, 0.2),
    )
    assert response.status_code == 422


def test_predictions_rejects_invalid_limit(client):
    response = client.get("/predictions?limit=0")
    assert response.status_code == 422


def test_health_endpoint_confirms_database_connection(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}
