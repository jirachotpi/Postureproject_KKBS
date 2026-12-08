"""API tests: the FastAPI app with the camera thread off and storage in a temp dir."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    os.environ.update({
        "POSTURE_DISABLE_CAMERA": "1",
        "POSTURE_CONFIG_FILE": str(tmp / "config.json"),
        "POSTURE_STATS_FILE": str(tmp / "stats.json"),
        "MONGO_URI": "mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=200",
    })
    main = importlib.import_module("main")
    with TestClient(main.app) as c:
        c.main = main
        yield c


def test_health_reports_json_storage(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["storage"] == "json"


def test_status_shape(client):
    body = client.get("/status").json()
    for key in ("state", "risk_score", "metric_scores", "metric_states",
                "is_calibrated", "is_calibrating", "camera_online"):
        assert key in body


def test_calibrate_starts_calibration(client):
    assert client.post("/calibrate").status_code == 200
    assert client.get("/status").json()["is_calibrating"] is True


def test_settings_update_persists_and_applies(client):
    r = client.post("/settings", json={"slump_threshold": 12})
    assert r.status_code == 200
    assert client.get("/settings").json()["slump_threshold"] == 12
    assert client.main.monitor.thresholds.slump["warn"] == 12


def test_settings_rejects_out_of_range_values(client):
    assert client.post("/settings", json={"fhp_threshold": -1}).status_code == 422


def test_camera_source_is_saved(client):
    client.post("/camera", json={"source": " 1 "})
    assert client.get("/settings").json()["camera_source"] == "1"


def test_history_summarises_each_day(client):
    stats = client.main.monitor.stats
    stats.update("GOOD", 3)
    stats.update("BAD", 1)
    history = client.get("/history").json()
    today = history[stats.today_key()]
    assert today["ergonomic_score"] == 75.0
    assert today["breakdown"]["BAD"] == 25.0
    assert client.get("/statistics").json()["total_sitting_seconds"] == 4
