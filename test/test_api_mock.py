"""Backend tests using mocked model inference; no DVC artifacts are needed."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend" / "src"))

import api
from api import app, histogram_quantile, resolve_threshold
from preprocessing import PreprocessingMaintenance

client = TestClient(app)
SENSOR = {
    "Type": "M",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100,
}


def fake_model(probability):
    classifier = MagicMock()
    classifier.predict_proba.side_effect = lambda frame: np.tile(
        [1 - probability, probability], (len(frame), 1)
    )
    return classifier


def ready_api(monkeypatch, probability=0.1):
    preprocessor = MagicMock()
    preprocessor.preprocess_inference.side_effect = lambda frame: frame
    monkeypatch.setattr(api, "preprocessor", preprocessor)
    monkeypatch.setattr(api, "model", fake_model(probability))
    monkeypatch.setattr(api, "decision_threshold", 0.5)


def test_root_and_liveness():
    assert "Predictive Maintenance" in client.get("/").json()["message"]
    assert client.get("/live").json()["status"] == "alive"


def test_health_is_degraded_without_champion(monkeypatch):
    monkeypatch.setattr(api, "model", None)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_predict_returns_failure_probability_and_risk(monkeypatch):
    ready_api(monkeypatch, probability=0.8)
    response = client.post("/predict", json=SENSOR)
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result == {
        "predicted_failure": 1,
        "failure_probability": 0.8,
        "risk_status": "high",
    }


def test_predict_accepts_a_batch_and_applies_threshold(monkeypatch):
    ready_api(monkeypatch, probability=0.4)
    response = client.post("/predict", json=[SENSOR, SENSOR])
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert all(item["risk_status"] == "normal" for item in response.json()["results"])


def test_predict_rejects_unknown_machine_type():
    response = client.post("/predict", json={**SENSOR, "Type": "X"})
    assert response.status_code == 422


def test_predict_is_unavailable_without_champion(monkeypatch):
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr(api, "preprocessor", None)
    assert client.post("/predict", json=SENSOR).status_code == 503


def test_csv_predictions_return_sensor_columns_and_failure_scores(monkeypatch):
    ready_api(monkeypatch, probability=0.9)
    csv = ",".join(SENSOR) + "\n" + ",".join(str(value) for value in SENSOR.values())
    response = client.post(
        "/predictCSV", files={"file": ("machines.csv", csv, "text/csv")}
    )
    assert response.status_code == 200
    header = response.text.splitlines()[0]
    assert header.endswith("predicted_failure,failure_probability,risk_status")


def test_metrics_endpoint_is_exposed():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "maintenance_predictions_total" in response.text


def test_drift_write_endpoint_uses_admin_token(monkeypatch):
    payload = {"drift_detected": True, "drift_score": 0.4, "drifted_features_count": 3}
    monkeypatch.setenv("API_ADMIN_TOKEN", "test-token")
    assert client.post("/update-drift-metrics", json=payload).status_code == 401
    response = client.post(
        "/update-drift-metrics",
        json=payload,
        headers={"X-API-Token": "test-token"},
    )
    assert response.status_code == 200
    assert client.get("/drift-status").json()["drift_detected"] is True


def test_resolve_threshold_priority(monkeypatch):
    monkeypatch.delenv("FAILURE_THRESHOLD", raising=False)
    assert resolve_threshold({}) == 0.5
    assert resolve_threshold({"threshold": 0.73}) == 0.73
    monkeypatch.setenv("FAILURE_THRESHOLD", "0.3")
    assert resolve_threshold({"threshold": 0.73}) == 0.3
    monkeypatch.setenv("FAILURE_THRESHOLD", "1.5")
    with pytest.raises(ValueError, match="between 0 and 1"):
        resolve_threshold({})


def test_preprocessor_requires_all_six_sensor_features():
    with pytest.raises(ValueError, match="Missing required sensor columns"):
        PreprocessingMaintenance().preprocess_inference(pd.DataFrame([{"Type": "M"}]))


def test_preprocessor_rejects_non_finite_sensor_values():
    invalid = {**SENSOR, "Torque [Nm]": float("inf")}
    with pytest.raises(ValueError, match="finite"):
        PreprocessingMaintenance().preprocess_inference(pd.DataFrame([invalid]))
