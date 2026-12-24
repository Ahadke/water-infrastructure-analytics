# Validate API endpoints, data integrity and error handling

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_forecast_tasks():
    response = client.get("/api/forecasts")
    assert response.status_code == 200
    assert len(response.json()["tasks"]) == 6


def test_streamflow_forecast():
    response = client.get(
        "/api/forecasts/streamflow_1d?limit=10"
    )

    assert response.status_code == 200
    assert len(response.json()) == 10

    record = response.json()[0]

    assert "actual" in record
    assert "predicted" in record


def test_invalid_forecast():
    response = client.get(
        "/api/forecasts/invalid"
    )

    assert response.status_code == 404


def test_high_flow_risk():
    response = client.get(
        "/api/risk/1d?limit=10"
    )

    assert response.status_code == 200

    for record in response.json():
        if record["risk_score"] is not None:
            assert 0 <= record["risk_score"] <= 1


def test_wastewater_anomalies():
    response = client.get(
        "/api/wastewater/anomalies?limit=10"
    )

    assert response.status_code == 200
    assert len(response.json()) <= 10


def test_optimization():
    response = client.get("/api/optimization")

    assert response.status_code == 200
    assert len(response.json()) == 24


def test_uncertainty():
    response = client.get(
        "/api/uncertainty?limit=10"
    )

    assert response.status_code == 200

    for record in response.json():
        assert (
            record["lower_05"]
            <= record["median_50"]
            <= record["upper_95"]
        )


def test_forecasting_metrics():
    response = client.get(
        "/api/metrics/forecasting"
    )

    assert response.status_code == 200
    assert len(response.json()) > 0


def test_invalid_limit():
    response = client.get(
        "/api/forecasts/streamflow_1d?limit=-1"
    )

    assert response.status_code == 422