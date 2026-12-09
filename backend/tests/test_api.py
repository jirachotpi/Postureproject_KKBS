"""API tests: the FastAPI app with the camera thread off and storage in a temp dir."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    # A stand-in for the built dashboard (frontend/out)
    site = tmp / "site"
    (site / "settings").mkdir(parents=True)
    (site / "index.html").write_text("<html>dashboard</html>", encoding="utf-8")
    (site / "settings" / "index.html").write_text("<html>settings page</html>", encoding="utf-8")
    (site / "settings" / "__next.settings").mkdir()
    (site / "settings" / "__next.settings" / "__PAGE__.txt").write_text("page data", encoding="utf-8")
    os.environ.pop("HOST", None)
    os.environ.update({
        "ALLOWED_HOSTS": "testserver",  # TestClient's Host header
        "FRONTEND_DIR": str(site),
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


def test_camera_source_accepts_stream_urls(client):
    url = "http://192.168.1.20:4747/video"
    assert client.post("/camera", json={"source": url}).status_code == 200
    assert client.get("/settings").json()["camera_source"] == url


@pytest.mark.parametrize("source", [
    "C:/Users/me/Pictures/photo.jpg",  # OpenCV would read local files
    "file:///etc/passwd",
    "concat:a.mp4|b.mp4",              # FFmpeg protocol
    "123",                             # not a plausible camera index
    "http://",                         # no host
])
def test_camera_source_rejects_files_and_other_protocols(client, source):
    before = client.get("/settings").json()["camera_source"]
    assert client.post("/camera", json={"source": source}).status_code == 422
    assert client.get("/settings").json()["camera_source"] == before


def test_listens_only_on_this_computer_by_default(client):
    assert client.main.HOST == "127.0.0.1"


def test_unknown_host_names_are_refused(client):
    # DNS rebinding: a web page's own domain pointed at 127.0.0.1
    assert client.get("/video_feed", headers={"Host": "attacker.example"}).status_code == 400
    assert client.get("/health", headers={"Host": "localhost:8000"}).status_code == 200


def test_cors_allows_only_the_dev_dashboard(client):
    allowed = client.get("/status", headers={"Origin": "http://localhost:3000"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    other = client.get("/status", headers={"Origin": "https://some-website.example"})
    assert "access-control-allow-origin" not in other.headers


def test_serves_the_built_dashboard(client):
    assert "dashboard" in client.get("/").text
    assert "settings page" in client.get("/settings/").text


def test_settings_url_is_the_page_for_browsers_and_json_for_fetch(client):
    page = client.get("/settings", headers={"Accept": "text/html,*/*"}, follow_redirects=False)
    assert page.status_code in (302, 307)
    assert page.headers["location"] == "/settings/"
    api = client.get("/settings", headers={"Accept": "*/*"})
    assert "camera_source" in api.json()


def test_serves_nextjs_prefetch_files_from_their_folder(client):
    # Next.js 16 asks for __next.settings.__PAGE__.txt but writes __next.settings/__PAGE__.txt
    assert client.get("/settings/__next.settings.__PAGE__.txt").text == "page data"
    assert client.get("/settings/__next.other.__PAGE__.txt").status_code == 404
