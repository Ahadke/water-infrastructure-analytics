# Validate calibration, monitoring and API functionality

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from mlops.calibration import (
    conformal_radius,
    interval_metrics,
    expected_calibration_error
)

from mlops.drift import (
    calculate_psi,
    drift_status
)

from api.main import app


def test_conformal_radius():

    scores = np.arange(1, 21)

    radius = conformal_radius(
        scores,
        alpha=0.10
    )

    assert radius == 19


def test_invalid_conformal_alpha():

    with pytest.raises(ValueError):

        conformal_radius(
            [1, 2, 3],
            alpha=1.5
        )


def test_interval_coverage():

    actual = [5, 10, 15]
    lower = [3, 8, 13]
    upper = [7, 12, 17]

    result = interval_metrics(
        actual,
        lower,
        upper
    )

    assert result["empirical_coverage"] == 1.0
    assert result["mean_interval_width"] == 4.0


def test_interval_width():

    result = interval_metrics(
        [5, 10],
        [3, 8],
        [7, 12]
    )

    assert result["median_interval_width"] == 4


def test_calibration_error():

    actual = [0, 1, 0, 1]

    probabilities = [0, 1, 0, 1]

    assert expected_calibration_error(
        actual,
        probabilities
    ) == 0


def test_identical_distribution():

    reference = np.arange(100)

    psi = calculate_psi(
        reference,
        reference
    )

    assert abs(psi) < 1e-8


def test_shifted_distribution():

    reference = np.arange(100)

    shifted = reference + 500

    assert calculate_psi(
        reference,
        shifted
    ) > 0.25


def test_constant_distribution_drift():

    reference = np.zeros(100)

    shifted = np.ones(100)

    assert calculate_psi(
        reference,
        shifted
    ) > 0.25


def test_drift_thresholds():

    assert drift_status(0.05) == "Stable"

    assert drift_status(0.15) == "Moderate Drift"

    assert drift_status(0.30) == "High Drift"


def test_api_health():

    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200


def test_api_forecast_with_mock_data(monkeypatch):

    import api.main as api_module

    sample = pd.DataFrame({
        "date": pd.to_datetime([
            "2014-01-01",
            "2014-01-02"
        ]),
        "gauge_id": ["01543500", "01543500"],
        "actual": [10.0, 12.0],
        "predicted": [11.0, 12.5]
    })

    monkeypatch.setattr(
        api_module,
        "load_forecast",
        lambda task: sample
    )

    client = TestClient(app)

    response = client.get(
        "/api/forecasts/streamflow_1d?limit=1"
    )

    assert response.status_code == 200
    assert len(response.json()) == 1