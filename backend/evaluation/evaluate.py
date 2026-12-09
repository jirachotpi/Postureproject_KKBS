"""Measure how accurately the posture engine detects bad sitting posture.

Run from backend/:

    python -m evaluation.evaluate --labels path/to/labels.csv --out eval-report

labels.csv (one row per image, or per labelled video segment):

    path,label,subject,start_s,end_s,cva_deg,trunk_deg
    frames/p01_001.jpg,good,p01,,,54.2,3.1
    videos/p02.mp4,slouch,p02,12.0,20.0,,

- path       image or video, relative to the CSV file
- label      "good" (also upright/neutral/correct/0) or any bad-posture name
             such as forward_head, slouch, lean_forward
- subject    optional participant id; confidence intervals then resample people,
             not frames
- start_s, end_s  optional: for a video, the labelled segment; one frame is
             taken every --video-step seconds
- cva_deg, trunk_deg  optional reference angles measured by hand (e.g. Kinovea):
             the CVA proxy (shoulder-ear line vs horizontal) and the trunk's
             forward lean from vertical (forward positive, reclining negative);
             when present the report adds MAE, Bland-Altman and ICC
- ref_ear_x, ref_ear_y, ref_sh_x, ref_sh_y, ref_hip_x, ref_hip_y
             optional hand-marked keypoints of the side facing the camera, as
             fractions of the image width/height (0-1), for example from a
             YOLO-Pose dataset (see evaluation/from_yolo.py). The report then adds
             how far MediaPipe's points are from them, the reference angles
             computed from them, and the live rule applied to them, which
             separates pose-estimation errors from errors of the rule itself

Each frame is scored on its own with the live engine's formulas
(posture_engine.compute_posture_metrics + RiskScoreCalculator). The live
time buffer (15/30/60 s before WARNING/BAD/CRITICAL) is not applied, so these
are per-frame numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from posture_engine import (
    SIDE_VIEW_MAX_SHOULDER_GAP,
    AdaptiveThresholds,
    ErgonomicStateMachine,
    RiskScoreCalculator,
    compute_posture_metrics,
)
from evaluation import stats

GOOD_LABELS = {"good", "upright", "neutral", "correct", "0"}
MIN_VISIBILITY = 0.4  # same cut-off as the live engine
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Score per metric where a higher value means worse posture (CVA is inverted)
SCORES = {
    "risk_score": lambda m: m["risk_score"],
    "fhp_ratio": lambda m: m["fhp_ratio"],
    "cva (inverted)": lambda m: -m["cva"],
    "slump_angle": lambda m: m["slump_angle"],
    "arm_raise": lambda m: m["arm_raise"],
    "shoulder_sym": lambda m: m["shoulder_sym"],
}


def is_bad(label: str, good=GOOD_LABELS) -> bool:
    return label.strip().lower() not in good


def _num(v):
    try:
        return float(v) if v not in (None, "") else math.nan
    except ValueError:
        return math.nan


# ---------------------------------------------------------------------
# Frames and keypoints
# ---------------------------------------------------------------------
def iter_frames(row: dict, base: Path, step: float):
    """Yield (frame_id, BGR image) for one CSV row."""
    path = (base / row["path"]).resolve()
    if path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        yield row["path"], img
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        start = _num(row.get("start_s"))
        end = _num(row.get("end_s"))
        t = 0.0 if math.isnan(start) else start
        end = length if math.isnan(end) else min(end, length)
        while t <= end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if not ok:
                break
            yield f"{row['path']}@{t:.2f}s", img
            t += step
    finally:
        cap.release()


def keypoints(pose, img):
    """Side-view keypoints the way the live engine picks them (no smoothing).
    Returns (kpts, facing_dir) or (None, reason)."""
    h, w = img.shape[:2]
    res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.pose_landmarks:
        return None, "no_person"
    lm = res.pose_landmarks.landmark
    PL = mp.solutions.pose.PoseLandmark
    sides = {
        "left": (PL.LEFT_EAR, PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST, PL.LEFT_HIP),
        "right": (PL.RIGHT_EAR, PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST, PL.RIGHT_HIP),
    }
    vis = {s: sum(lm[e.value].visibility for e in es) for s, es in sides.items()}
    ear_e, sh_e, elbow_e, _, hip_e = sides["left" if vis["left"] > vis["right"] else "right"]

    def pt(e):
        l = lm[e.value]
        return (l.x * w, l.y * h) if l.visibility > MIN_VISIBILITY else None

    k = {"ear": pt(ear_e), "sh": pt(sh_e), "hip": pt(hip_e), "elbow": pt(elbow_e),
         "lsh": pt(PL.LEFT_SHOULDER), "rsh": pt(PL.RIGHT_SHOULDER)}
    if not (k["ear"] and k["sh"] and k["hip"]):
        return None, "ear_shoulder_or_hip_hidden"
    facing = 1 if lm[PL.NOSE.value].x > lm[ear_e.value].x else -1
    return k, facing


def score_frame(k, facing, th: AdaptiveThresholds) -> dict:
    torso = math.hypot(k["sh"][0] - k["hip"][0], k["sh"][1] - k["hip"][1])
    m = compute_posture_metrics(k["ear"], k["sh"], k["hip"], k["elbow"],
                                k["lsh"], k["rsh"], facing, torso)
    risk, _ = RiskScoreCalculator().compute(m["fhp_ratio"], m["slump_angle"],
                                            m["arm_raise"], m["shoulder_sym"], th)
    m["risk_score"] = risk
    m["pred_bad"] = risk > ErgonomicStateMachine.RISK_THRESHOLD
    m["any_metric_bad"] = (abs(m["fhp_ratio"]) > th.fhp["warn"] or m["slump_angle"] > th.slump["warn"]
                           or m["arm_raise"] > th.arm_raise["warn"]
                           or m["shoulder_sym"] > th.shoulder_sym["warn"])
    m["side_on"] = m["shoulder_gap"] <= SIDE_VIEW_MAX_SHOULDER_GAP
    return m


REF_POINTS = ("ear", "sh", "hip")


def reference_keypoints(row: dict, img) -> dict | None:
    """Hand-marked ear/shoulder/hip in pixels, or None if any is missing."""
    h, w = img.shape[:2]
    pts = {}
    for name in REF_POINTS:
        x, y = _num(row.get(f"ref_{name}_x")), _num(row.get(f"ref_{name}_y"))
        if math.isnan(x) or math.isnan(y):
            return None
        pts[name] = (x * w, y * h)
    return pts


def score_reference(ref: dict, k: dict, facing: int, th: AdaptiveThresholds) -> dict:
    """Compare MediaPipe with hand-marked keypoints and apply the live rule to the
    hand-marked ear/shoulder/hip (elbow and the shoulder pair stay MediaPipe's,
    since the reference has no such points)."""
    torso = math.hypot(ref["sh"][0] - ref["hip"][0], ref["sh"][1] - ref["hip"][1])
    if torso <= 0:
        return {}
    out = {f"kp_err_{n}": math.hypot(k[n][0] - ref[n][0], k[n][1] - ref[n][1]) / torso
           for n in REF_POINTS}
    m = compute_posture_metrics(ref["ear"], ref["sh"], ref["hip"], k["elbow"],
                                k["lsh"], k["rsh"], facing, torso)
    risk, _ = RiskScoreCalculator().compute(m["fhp_ratio"], m["slump_angle"],
                                            m["arm_raise"], m["shoulder_sym"], th)
    out.update(ref_fhp=m["fhp_ratio"], ref_risk_score=risk,
               ref_pred_bad=risk > ErgonomicStateMachine.RISK_THRESHOLD,
               ref_cva_kp=m["cva"], ref_trunk_kp=m["trunk_lean"])
    return out


def keypoint_error_summary(rows) -> dict:
    """Error per joint as a share of the hand-marked torso length; PCK@0.1 is the
    share of frames within 10% of the torso (a common pose-estimation measure)."""
    out = {}
    for n in REF_POINTS:
        e = np.array([r[f"kp_err_{n}"] for r in rows if f"kp_err_{n}" in r], float)
        out[n] = ({"n": int(len(e)), "mean": float(e.mean()), "median": float(np.median(e)),
                   "pck_0.1": float((e <= 0.1).mean()), "pck_0.2": float((e <= 0.2).mean())}
                  if len(e) else {"n": 0})
    return out


# ---------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------
def classification_block(rows, rules=("pred_bad", "any_metric_bad")):
    if not rows:
        return None
    y = [r["true_bad"] for r in rows]
    groups = [r["subject"] for r in rows] if all(r["subject"] for r in rows) else None
    out = {}
    for rule in rules:
        p = [r[rule] for r in rows]
        m = stats.binary_metrics(y, p)
        for key in ("accuracy", "f1", "recall", "specificity"):
            m[f"{key}_ci95"] = stats.bootstrap_ci(y, p, key, groups=groups)
        out[rule] = m
    out["per_metric"] = {
        name: {"auc": stats.roc_auc(y, [f(r) for r in rows]),
               **stats.youden_threshold(y, [f(r) for r in rows])}
        for name, f in SCORES.items()
    }
    return out


def evaluate(labels: Path, step: float, complexity: int, th: AdaptiveThresholds,
             good=GOOD_LABELS):
    base = labels.parent
    with labels.open(newline="", encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    if not table or "path" not in table[0] or "label" not in table[0]:
        raise SystemExit("labels.csv needs at least the columns: path,label")

    results, failures = [], {}
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=complexity,
                                min_detection_confidence=0.5) as pose:
        for row in table:
            for frame_id, img in iter_frames(row, base, step):
                k, facing = keypoints(pose, img)
                rec = {"frame": frame_id, "label": row["label"].strip(),
                       "true_bad": is_bad(row["label"], good), "subject": (row.get("subject") or "").strip(),
                       "ref_cva": _num(row.get("cva_deg")), "ref_trunk": _num(row.get("trunk_deg"))}
                ref = reference_keypoints(row, img)
                rec["has_ref_kp"] = ref is not None
                if k is None:
                    failures[facing] = failures.get(facing, 0) + 1
                    rec["detected"] = False
                else:
                    rec.update(score_frame(k, facing, th), detected=True)
                    if ref is not None:
                        rec.update(score_reference(ref, k, facing, th))
                        # hand-measured angles win over ones computed from hand-marked points
                        if math.isnan(rec["ref_cva"]) and "ref_cva_kp" in rec:
                            rec["ref_cva"] = rec["ref_cva_kp"]
                        if math.isnan(rec["ref_trunk"]) and "ref_trunk_kp" in rec:
                            rec["ref_trunk"] = rec["ref_trunk_kp"]
                results.append(rec)
                print(f"\r{len(results)} frames", end="", file=sys.stderr)
    print(file=sys.stderr)
    return results, build_report(results, failures, th)


def build_report(results: list, failures: dict, th: AdaptiveThresholds) -> dict:
    det = [r for r in results if r["detected"]]
    with_ref = [r for r in det if "ref_pred_bad" in r]
    report = {
        "frames": len(results),
        "detected": len(det),
        "detection_rate": len(det) / len(results) if results else math.nan,
        "detection_failures": failures,
        "thresholds": th.to_dict(),
        "risk_threshold": ErgonomicStateMachine.RISK_THRESHOLD,
        "side_on_rate": float(np.mean([r["side_on"] for r in det])) if det else math.nan,
        "all_detected": classification_block(det),
        "side_on_only": classification_block([r for r in det if r["side_on"]]),
        "per_label": {},
        "angle_agreement": {
            "cva": stats.agreement([r["cva"] for r in det], [r["ref_cva"] for r in det]),
            "trunk": stats.agreement([r["trunk_lean"] for r in det], [r["ref_trunk"] for r in det]),
        },
        "reference_keypoints": {
            "frames_with_reference": sum(bool(r.get("has_ref_kp")) for r in results),
            "detected_with_reference": len(with_ref),
            "keypoint_error": keypoint_error_summary(with_ref),
            # the same frames scored twice: MediaPipe's points vs hand-marked points
            "classification": classification_block(with_ref, rules=("pred_bad", "ref_pred_bad")),
        },
    }
    for lab in sorted({r["label"] for r in results}):
        rs = [r for r in results if r["label"] == lab]
        ds = [r for r in rs if r["detected"]]
        report["per_label"][lab] = {
            "frames": len(rs), "detected": len(ds),
            "predicted_bad_rate": float(np.mean([r["pred_bad"] for r in ds])) if ds else math.nan,
            **{f"mean_{m}": float(np.mean([r[m] for r in ds])) if ds else math.nan
               for m in ("risk_score", "fhp_ratio", "cva", "slump_angle", "arm_raise", "shoulder_sym")},
        }
    return report


def _f(v, d=3):
    if isinstance(v, (tuple, list)):
        return "–" if any(math.isnan(x) for x in v) else f"{v[0]:.{d}f}–{v[1]:.{d}f}"
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def markdown(rep: dict) -> str:
    rate = rep["detection_rate"] * 100 if rep["frames"] else math.nan
    L = ["# Posture engine accuracy report", "",
         f"- Frames: **{rep['frames']}**, pose found: **{rep['detected']}** ({_f(rate, 1)}%)",
         f"- Detection failures: {rep['detection_failures'] or 'none'}",
         f"- Frames with a side-on camera (shoulder gap ≤ {SIDE_VIEW_MAX_SHOULDER_GAP}): "
         f"{_f(rep['side_on_rate'] * 100, 1)}%",
         f"- Bad posture = risk score > {rep['risk_threshold']} (per frame, no time buffer)", ""]
    for title, key in (("All detected frames", "all_detected"), ("Side-on frames only", "side_on_only")):
        blk = rep[key]
        L += [f"## {title}", ""]
        if not blk:
            L += ["No frames.", ""]
            continue
        L += ["| Rule | n | Accuracy (95% CI) | Precision | Recall (95% CI) | Specificity | F1 (95% CI) | κ |",
              "| :-- | --: | :-- | --: | :-- | --: | :-- | --: |"]
        for rule, name in (("pred_bad", "Risk score (live rule)"), ("any_metric_bad", "Any metric over warn")):
            m = blk[rule]
            L.append(f"| {name} | {m['n']} | {_f(m['accuracy'])} ({_f(m['accuracy_ci95'])}) | "
                     f"{_f(m['precision'])} | {_f(m['recall'])} ({_f(m['recall_ci95'])}) | "
                     f"{_f(m['specificity'])} | {_f(m['f1'])} ({_f(m['f1_ci95'])}) | {_f(m['kappa'])} |")
        m = blk["pred_bad"]
        L += ["", f"Confusion (risk rule): TP {m['tp']} · FP {m['fp']} · TN {m['tn']} · FN {m['fn']}", "",
              "| Metric | ROC AUC | Best threshold (Youden) | Recall | Specificity |",
              "| :-- | --: | --: | --: | --: |"]
        for name, v in blk["per_metric"].items():
            L.append(f"| {name} | {_f(v['auc'])} | {_f(v['threshold'])} | {_f(v['recall'])} | {_f(v['specificity'])} |")
        L.append("")
    L += ["## Per label", "",
          "| Label | Frames | Detected | Predicted bad | Risk | FHP ratio | CVA° | Slump° | Arm° | Shoulder sym |",
          "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for lab, v in rep["per_label"].items():
        L.append(f"| {lab} | {v['frames']} | {v['detected']} | {_f(v['predicted_bad_rate'] * 100, 1)}% | "
                 f"{_f(v['mean_risk_score'], 1)} | {_f(v['mean_fhp_ratio'])} | {_f(v['mean_cva'], 1)} | "
                 f"{_f(v['mean_slump_angle'], 1)} | {_f(v['mean_arm_raise'], 1)} | {_f(v['mean_shoulder_sym'])} |")
    refk = rep["reference_keypoints"]
    if refk["frames_with_reference"]:
        L += ["", "## Hand-marked keypoints", "",
              f"Frames with hand-marked ear/shoulder/hip: {refk['frames_with_reference']}, "
              f"of which MediaPipe found a pose in {refk['detected_with_reference']}.", "",
              "Distance from MediaPipe's point to the hand-marked one, as a share of the torso length:", "",
              "| Point | n | Mean | Median | Within 10% (PCK@0.1) | Within 20% |",
              "| :-- | --: | --: | --: | --: | --: |"]
        for name, e in refk["keypoint_error"].items():
            if e["n"]:
                L.append(f"| {name} | {e['n']} | {_f(e['mean'])} | {_f(e['median'])} | "
                         f"{_f(e['pck_0.1'] * 100, 1)}% | {_f(e['pck_0.2'] * 100, 1)}% |")
        blk = refk["classification"]
        if blk:
            L += ["", "The live rule on the same frames, from MediaPipe's points and from the hand-marked "
                  "ones. If both rows are equally wrong, the rule or its thresholds are the problem, "
                  "not the pose model.", "",
                  "| Keypoints | n | Accuracy (95% CI) | Recall | Specificity | F1 | κ |",
                  "| :-- | --: | :-- | --: | --: | --: | --: |"]
            for rule, name in (("pred_bad", "MediaPipe"), ("ref_pred_bad", "Hand-marked")):
                m = blk[rule]
                L.append(f"| {name} | {m['n']} | {_f(m['accuracy'])} ({_f(m['accuracy_ci95'])}) | "
                         f"{_f(m['recall'])} | {_f(m['specificity'])} | {_f(m['f1'])} | {_f(m['kappa'])} |")
    L += ["", "## Agreement with hand-measured angles", ""]
    for name, a in rep["angle_agreement"].items():
        if a.get("n", 0) < 2:
            L.append(f"- {name}: no reference values")
        else:
            L.append(f"- {name} (n={a['n']}): MAE {_f(a['mae'], 2)}°, RMSE {_f(a['rmse'], 2)}°, "
                     f"bias {_f(a['bias'], 2)}°, Bland-Altman {_f(a['loa_low'], 2)} to {_f(a['loa_high'], 2)}°, "
                     f"r {_f(a['pearson_r'])}, ICC(2,1) {_f(a['icc_2_1'])}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval-report"))
    ap.add_argument("--video-step", type=float, default=0.5, help="seconds between sampled video frames")
    ap.add_argument("--model-complexity", type=int, choices=(0, 1, 2), default=1,
                    help="MediaPipe model: 0 lite, 1 full (live default), 2 heavy")
    ap.add_argument("--good-labels", default=",".join(sorted(GOOD_LABELS)),
                    help="comma-separated labels that count as good posture "
                         "(e.g. add leaning_backward to treat reclining as fine)")
    ap.add_argument("--config", type=Path,
                    help="config.json whose calibrated thresholds to use (default: engine defaults)")
    a = ap.parse_args(argv)

    th = AdaptiveThresholds()
    if a.config:
        th.from_dict(json.loads(a.config.read_text(encoding="utf-8")).get("thresholds_data"))

    good = {g.strip().lower() for g in a.good_labels.split(",") if g.strip()}
    results, report = evaluate(a.labels, a.video_step, a.model_complexity, th, good)
    a.out.mkdir(parents=True, exist_ok=True)
    cols = ["frame", "subject", "label", "true_bad", "detected", "pred_bad", "any_metric_bad", "risk_score",
            "fhp_ratio", "cva", "slump_angle", "trunk_lean", "arm_raise", "shoulder_sym", "shoulder_gap",
            "side_on", "ref_cva", "ref_trunk", "has_ref_kp", "kp_err_ear", "kp_err_sh", "kp_err_hip",
            "ref_fhp", "ref_risk_score", "ref_pred_bad"]
    with (a.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    (a.out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    md = markdown(report)
    (a.out / "report.md").write_text(md, encoding="utf-8")
    # Windows consoles default to cp1252, which has no ≤ ° κ
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(md)
    print(f"Saved {a.out / 'report.md'}, report.json and predictions.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
