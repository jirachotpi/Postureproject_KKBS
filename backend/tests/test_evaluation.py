"""Tests for the accuracy statistics and the shared posture metric function."""
import math

import pytest

from evaluation import stats
from posture_engine import AdaptiveThresholds, compute_posture_metrics


# ---------------------------------------------------------------------
# Classification statistics
# ---------------------------------------------------------------------
def test_binary_metrics_known_counts():
    # 20 TP, 10 FN, 5 FP, 15 TN
    y = [1] * 30 + [0] * 20
    p = [1] * 20 + [0] * 10 + [1] * 5 + [0] * 15
    m = stats.binary_metrics(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (20, 10, 5, 15)
    assert m["accuracy"] == pytest.approx(0.70)
    assert m["precision"] == pytest.approx(0.80)
    assert m["recall"] == pytest.approx(20 / 30)
    assert m["specificity"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(40 / 55)
    # expected agreement = (25*30 + 25*20) / 50^2 = 0.5, so kappa = (0.7-0.5)/0.5
    assert m["kappa"] == pytest.approx(0.40)


def test_roc_auc_ranks_and_ties():
    assert stats.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert stats.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert stats.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert stats.roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert math.isnan(stats.roc_auc([1, 1], [0.1, 0.2]))


def test_youden_threshold_separates_classes():
    best = stats.youden_threshold([0, 0, 0, 1, 1], [5, 7, 9, 12, 15])
    assert best["threshold"] == 12
    assert best["youden_j"] == pytest.approx(1.0)


def test_icc_matches_shrout_fleiss_example():
    # Shrout & Fleiss (1979), Table 2: ICC(2,1) = 0.29
    ratings = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8],
               [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    assert stats.icc_2_1(ratings) == pytest.approx(0.29, abs=0.005)


def test_agreement_bias_and_limits():
    ref = [40.0, 45.0, 50.0, 55.0, 60.0]
    a = stats.agreement([r + 2 for r in ref], ref)
    assert a["mae"] == pytest.approx(2.0)
    assert a["bias"] == pytest.approx(2.0)
    assert a["loa_low"] == pytest.approx(2.0) and a["loa_high"] == pytest.approx(2.0)
    assert a["pearson_r"] == pytest.approx(1.0)
    assert a["icc_2_1"] < 1.0  # a constant offset lowers absolute agreement
    assert stats.agreement(ref, ref)["icc_2_1"] == pytest.approx(1.0)
    assert stats.agreement([1.0, math.nan], [1.0, 2.0])["n"] == 1


def test_bootstrap_ci_resamples_subjects():
    y = [1, 1, 0, 0] * 5
    p = [1, 0, 0, 0] * 5
    subjects = [f"p{i // 4}" for i in range(20)]
    lo, hi = stats.bootstrap_ci(y, p, "accuracy", groups=subjects, n_boot=200)
    # every subject has identical frames, so any resample gives accuracy 0.75
    assert lo == pytest.approx(0.75) and hi == pytest.approx(0.75)
    assert all(math.isnan(v) for v in stats.bootstrap_ci(y, p, "accuracy", groups=["one"] * 20))


# ---------------------------------------------------------------------
# Shared metric function (image coordinates: y grows downwards)
# ---------------------------------------------------------------------
def _metrics(ear, sh=(100, 200), hip=(100, 400), elbow=None, lsh=None, rsh=None, facing=1):
    torso = math.hypot(sh[0] - hip[0], sh[1] - hip[1])
    return compute_posture_metrics(ear, sh, hip, elbow, lsh, rsh, facing, torso)


def test_upright_side_view():
    m = _metrics(ear=(100, 100), lsh=(100, 200), rsh=(104, 203))
    assert m["cva"] == pytest.approx(90.0)
    assert m["fhp_ratio"] == pytest.approx(0.0)
    assert m["slump_angle"] == pytest.approx(0.0)
    assert m["shoulder_gap"] == pytest.approx(0.02)


def test_forward_head_lowers_cva_and_raises_fhp():
    m = _metrics(ear=(200, 100))  # ear 100 px ahead and 100 px above the shoulder
    assert m["cva"] == pytest.approx(45.0)
    assert m["fhp_ratio"] == pytest.approx(0.5)
    # the same posture filmed from the other side gives the same numbers
    mirrored = _metrics(ear=(0, 100), facing=-1)
    assert mirrored["cva"] == pytest.approx(45.0)
    assert mirrored["fhp_ratio"] == pytest.approx(0.5)


def test_slump_and_arm_angles():
    m = _metrics(ear=(100, 100), hip=(0, 400), elbow=(100, 300))
    assert m["slump_angle"] == pytest.approx(math.degrees(math.atan2(100, 200)))
    assert m["arm_raise"] == pytest.approx(26.565, abs=0.01)


def test_frontal_camera_is_flagged_by_shoulder_gap():
    m = _metrics(ear=(100, 100), lsh=(20, 200), rsh=(180, 200))
    assert m["shoulder_gap"] == pytest.approx(0.8)


# ---------------------------------------------------------------------
# Report building (no MediaPipe needed)
# ---------------------------------------------------------------------
def test_report_from_scored_frames(tmp_path):
    from evaluation.evaluate import build_report, is_bad, markdown, score_frame

    assert not is_bad(" Good ") and is_bad("slouch")
    th = AdaptiveThresholds()
    upright = {"ear": (100, 100), "sh": (100, 200), "hip": (100, 400), "elbow": (100, 300),
               "lsh": (100, 200), "rsh": (102, 200)}
    slouch = {**upright, "ear": (190, 130), "hip": (10, 400)}
    results = []
    for i, (k, label) in enumerate([(upright, "good"), (slouch, "slouch")] * 3):
        rec = {"frame": str(i), "label": label, "true_bad": is_bad(label), "subject": f"p{i // 2}",
               "ref_cva": math.nan, "ref_trunk": math.nan, "detected": True}
        rec.update(score_frame(k, 1, th))
        results.append(rec)
    results.append({"frame": "x", "label": "good", "true_bad": False, "subject": "p9",
                    "ref_cva": math.nan, "ref_trunk": math.nan, "detected": False})

    rep = build_report(results, {"no_person": 1}, th)
    assert rep["detected"] == 6 and rep["frames"] == 7
    live = rep["all_detected"]["pred_bad"]
    assert (live["tp"], live["tn"], live["fp"], live["fn"]) == (3, 3, 0, 0)
    assert rep["all_detected"]["per_metric"]["slump_angle"]["auc"] == 1.0
    assert rep["per_label"]["good"]["frames"] == 4
    md = markdown(rep)
    assert "Risk score (live rule)" in md and "no reference values" in md
