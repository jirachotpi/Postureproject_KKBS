"""Tests for the accuracy statistics and the shared posture metric function."""
import math

import pytest

from evaluation import stats
from posture_engine import AdaptiveThresholds, SideViewCheck, compute_posture_metrics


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


def test_reclining_is_not_slumping():
    # hip ahead of the shoulder in the facing direction = leaning back
    back = _metrics(ear=(100, 100), hip=(200, 400))
    assert back["trunk_lean"] == pytest.approx(-math.degrees(math.atan2(100, 200)))
    assert back["slump_angle"] == 0.0
    # mirrored camera: the same forward lean must still count
    fwd = _metrics(ear=(0, 100), hip=(200, 400), facing=-1)
    assert fwd["slump_angle"] == pytest.approx(math.degrees(math.atan2(100, 200)))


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


# ---------------------------------------------------------------------
# Side-on camera check (drives the dashboard's camera-angle warning)
# ---------------------------------------------------------------------
SH, HIP = (100, 200), (100, 400)  # torso 200 px


def test_side_view_check_needs_a_majority_of_angled_frames():
    chk = SideViewCheck(window=10)
    assert chk.side_on  # no evidence yet: do not warn
    for _ in range(4):
        chk.update((20, 200), (180, 200), SH, HIP)  # shoulders 160 px apart: angled
    for _ in range(6):
        chk.update((98, 200), (104, 200), SH, HIP)  # overlapping: side-on
    assert chk.side_on
    for _ in range(5):
        chk.update((20, 200), (180, 200), SH, HIP)  # last 10: 5 side-on, 5 angled (tie)
    assert chk.side_on  # a tie does not warn
    chk.update((20, 200), (180, 200), SH, HIP)  # last 10: 4 side-on, 6 angled
    assert not chk.side_on


def test_side_view_check_ignores_hidden_shoulder_and_resets():
    chk = SideViewCheck(window=5)
    for _ in range(5):
        chk.update((20, 200), (180, 200), SH, HIP)
    assert not chk.side_on
    for _ in range(10):
        chk.update((98, 200), None, SH, HIP)  # far shoulder hidden: no vote
    assert not chk.side_on
    chk.reset()
    assert chk.side_on


# ---------------------------------------------------------------------
# YOLO dataset conversion and hand-marked keypoints
# ---------------------------------------------------------------------
def _yolo_dataset(root):
    import cv2
    import numpy as np

    root.mkdir(parents=True)
    (root / "data.yaml").write_text("nc: 2\nnames: ['Bad', 'Good']\nkpt_shape: [3, 3]\n")
    files = {
        # largest box is Good; a smaller Bad box must be ignored. Points: hip, shoulder, ear
        ("train", "p1_jpg.rf.aaa"): "0 0.2 0.2 0.1 0.1\n1 0.5 0.5 0.4 0.8 0.50 0.80 2 0.52 0.40 2 0.55 0.20 2\n",
        # an augmented copy of p1 with the other label: dropped, counted as a conflict
        ("train", "p1_jpg.rf.bbb"): "0 0.5 0.5 0.4 0.8 0.50 0.80 2 0.52 0.40 2 0.55 0.20 2\n",
        # ear hidden (visibility 0)
        ("valid", "p2_jpg.rf.ccc"): "0 0.5 0.5 0.4 0.8 0.40 0.80 2 0.45 0.40 2 0 0 0\n",
    }
    for (split, stem), text in files.items():
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"), np.zeros((8, 8, 3), np.uint8))
        (root / split / "labels" / f"{stem}.txt").write_text(text)


def test_from_yolo_keeps_one_copy_per_photo_with_keypoints(tmp_path):
    import csv

    from evaluation.from_yolo import convert

    _yolo_dataset(tmp_path / "ds")
    out = tmp_path / "labels.csv"
    summary = convert(tmp_path / "ds", out, ["hip", "shoulder", "ear"])
    assert summary["rows"] == 2 and summary["copies_with_other_label"] == 1
    rows = {r["subject"]: r for r in csv.DictReader(out.open())}
    p1 = rows["p1_jpg"]
    assert p1["label"] == "good" and p1["path"] == "ds/train/images/p1_jpg.rf.aaa.jpg"
    assert (p1["ref_ear_x"], p1["ref_sh_y"], p1["ref_hip_y"]) == ("0.55000", "0.40000", "0.80000")
    assert rows["p2_jpg"]["label"] == "bad" and rows["p2_jpg"]["ref_ear_x"] == ""


def test_yaml_value_reads_block_names():
    from evaluation.from_yolo import normalise_label, yaml_value

    text = "path: x\nnames:\n  0: good_posture\n  1: leaning_forward\nnc: 2\n"
    assert yaml_value(text, "names") == ["good_posture", "leaning_forward"]
    assert yaml_value("names: [Bad, Good]\n", "names") == ["Bad", "Good"]
    assert normalise_label("Good Posture") == "good"


def test_reference_keypoints_score_like_mediapipe_when_they_agree():
    import numpy as np

    from evaluation.evaluate import reference_keypoints, score_frame, score_reference

    img = np.zeros((400, 200, 3), np.uint8)  # h=400, w=200
    k = {"ear": (130, 100), "sh": (100, 200), "hip": (100, 400), "elbow": None, "lsh": None, "rsh": None}
    row = {"ref_ear_x": "0.65", "ref_ear_y": "0.25", "ref_sh_x": "0.5", "ref_sh_y": "0.5",
           "ref_hip_x": "0.5", "ref_hip_y": "1.0"}
    ref = reference_keypoints(row, img)
    assert ref == {"ear": (130, 100), "sh": (100, 200), "hip": (100, 400)}
    th = AdaptiveThresholds()
    out = score_reference(ref, k, 1, th)
    assert out["kp_err_ear"] == pytest.approx(0) and out["kp_err_hip"] == pytest.approx(0)
    assert out["ref_pred_bad"] == score_frame(k, 1, th)["pred_bad"]
    # MediaPipe's ear 20 px (10% of the 200 px torso) off the hand-marked one
    out = score_reference(ref, {**k, "ear": (150, 100)}, 1, th)
    assert out["kp_err_ear"] == pytest.approx(0.1)
    assert reference_keypoints({**row, "ref_ear_x": ""}, img) is None
