"""Unit tests for the pure logic in posture_engine (no camera, no MongoDB)."""
import json

import pytest

import posture_engine as pe
from posture_engine import (
    AdaptiveThresholds,
    ErgonomicStateMachine,
    MetricStateMachine,
    PostureConfig,
    PostureStatistics,
    RiskScoreCalculator,
    angle_3pts,
)


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(pe.time, "monotonic", c)
    return c


def test_angle_3pts_right_angle():
    assert angle_3pts((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0)


def test_risk_score_is_zero_for_perfect_posture():
    score, parts = RiskScoreCalculator().compute(0, 0, 0, 0, AdaptiveThresholds())
    assert score == 0
    assert parts == {"head": 0, "spine": 0, "arm": 0, "shoulder": 0}


def test_risk_score_maps_warning_level_to_50():
    th = AdaptiveThresholds()
    score, parts = RiskScoreCalculator().compute(
        th.fhp["warn"], th.slump["warn"], th.arm_raise["warn"], th.shoulder_sym["warn"], th)
    assert all(v == pytest.approx(50, abs=0.1) for v in parts.values())
    assert score == pytest.approx(50, abs=0.1)


def test_risk_score_is_capped_at_100():
    score, _ = RiskScoreCalculator().compute(5, 180, 180, 5, AdaptiveThresholds())
    assert score == 100


def test_metric_state_machine_escalates_over_time(clock):
    sm = MetricStateMachine("head")
    assert sm.update(True) == "GOOD"          # just started slouching
    clock.t += MetricStateMachine.WARN_SEC
    assert sm.update(True) == "WARNING"
    clock.t += MetricStateMachine.BAD_SEC - MetricStateMachine.WARN_SEC
    assert sm.update(True) == "BAD"
    clock.t += MetricStateMachine.CRIT_SEC
    assert sm.update(True) == "CRITICAL"
    assert sm.update(False) == "GOOD"         # sitting straight resets at once


def test_overall_state_machine_uses_risk_threshold(clock):
    sm = ErgonomicStateMachine()
    sm.update(ErgonomicStateMachine.RISK_THRESHOLD + 1)
    clock.t += ErgonomicStateMachine.BAD_SEC
    assert sm.update(ErgonomicStateMachine.RISK_THRESHOLD + 1) == "BAD"
    assert sm.update(ErgonomicStateMachine.RISK_THRESHOLD - 1) == "GOOD"


def test_calibration_personalises_but_never_goes_below_floor():
    th = AdaptiveThresholds()
    for _ in range(30):
        th.collect(fhp=0.0, slump=2.0, arm_raise=10.0, shoulder_sym=0.0)
    th.finalize()
    assert th.is_calibrated
    assert th.slump["warn"] == 8.0           # floor, since the user's baseline is tiny
    assert th.fhp["warn"] == 0.07


def test_calibration_raises_thresholds_for_a_naturally_leaning_user():
    th = AdaptiveThresholds()
    for i in range(30):
        th.collect(fhp=0.0, slump=20.0 + (i % 3), arm_raise=10.0, shoulder_sym=0.0)
    th.finalize()
    assert th.slump["warn"] > 20.0


def test_config_round_trip(tmp_path):
    path = tmp_path / "config.json"
    cfg = PostureConfig(str(path))
    assert cfg.data["camera_source"] == "0"
    cfg.save({"camera_source": "1", "slump_threshold": 12.5})
    again = PostureConfig(str(path))
    assert again.data["camera_source"] == "1"
    assert again.data["slump_threshold"] == 12.5


def test_config_recovers_from_corrupt_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json")
    cfg = PostureConfig(str(path))
    assert cfg.data["slump_threshold"] == cfg.defaults["slump_threshold"]


@pytest.fixture
def json_stats(tmp_path):
    # Point at a port nothing listens on so the JSON fallback is used
    return PostureStatistics(mongo_uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=200",
                             fallback_path=str(tmp_path / "stats.json"))


def test_stats_fall_back_to_json_without_mongodb(json_stats, tmp_path):
    assert json_stats.backend == "json"
    json_stats.update("GOOD", 1)
    json_stats.update("GOOD", 1)
    json_stats.update("BAD", 1)
    json_stats.update("AWAY", 1)              # not a sitting state: ignored
    today = json_stats.today()
    assert today["total_sitting_seconds"] == 3
    assert today["states"] == {"GOOD": 2, "WARNING": 0, "BAD": 1, "CRITICAL": 0}
    saved = json.loads((tmp_path / "stats.json").read_text())
    assert saved[today["_id"]]["total_sitting_seconds"] == 3


def test_stats_start_a_new_day_after_midnight(json_stats, monkeypatch):
    monkeypatch.setattr(PostureStatistics, "today_key", staticmethod(lambda: "2026-01-01"))
    json_stats.update("GOOD", 5)
    monkeypatch.setattr(PostureStatistics, "today_key", staticmethod(lambda: "2026-01-02"))
    json_stats.update("WARNING", 2)
    history = json_stats.history()
    assert list(history) == ["2026-01-01", "2026-01-02"]
    assert history["2026-01-01"]["states"]["GOOD"] == 5
    assert history["2026-01-02"]["states"]["WARNING"] == 2
