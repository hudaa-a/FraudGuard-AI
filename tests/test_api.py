from fastapi.testclient import TestClient

from fraudguard import api
from fraudguard.config import FEATURE_COLUMNS


def test_missing_model_does_not_score(monkeypatch):
    monkeypatch.setattr(api, "_load_artifacts", lambda: (None, None))
    payload = {column: 0.0 for column in FEATURE_COLUMNS}

    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
        assert health.json()["threshold"] == 0.8

        response = client.post("/predict", json=payload)
        assert response.status_code == 503
