"""Turn a YOLO / YOLO-Pose dataset (for example a Roboflow export on Kaggle) into
the labels.csv that evaluation/evaluate.py reads.

Run from backend/:

    python -m evaluation.from_yolo --dataset eval-data/kaggle/roboflow_3kpt_sideview_655 \\
        --out eval-data/kaggle/labels_3kpt.csv

- Reads data.yaml for the class names, then every <split>/labels/*.txt and the
  image with the same name in <split>/images/.
- Each image gets the class of its largest box. Class names that start with
  "good" become "good"; the rest are kept as they are (bad, slouch, ...).
- YOLO-Pose rows carry keypoints after the box (x y [visibility] per point);
  --kpt-order names them, and ear, shoulder and hip become the
  ref_*_x / ref_*_y columns (fractions of the image size).
- Roboflow names augmented copies <source>_jpg.rf.<hash>.jpg. The <source> part
  becomes the subject and only its first copy is kept (--keep-copies keeps all),
  so one photo is not counted several times and confidence intervals resample
  photos rather than copies.
"""
from __future__ import annotations

import argparse
import ast
import csv
import os
import re
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
REF_NAMES = {"ear": "ear", "head": "ear", "shoulder": "sh", "sh": "sh", "hip": "hip"}


def yaml_value(text: str, key: str):
    """Read one top-level key of a simple data.yaml without needing PyYAML.
    Handles `key: [a, b]`, `key: {0: a}` and block lists/maps below the key."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(rf"^{re.escape(key)}\s*:\s*(.*)$", line)
        if not m:
            continue
        rest = m.group(1).split(" #")[0].strip()
        if rest:
            try:
                return ast.literal_eval(rest)
            except (ValueError, SyntaxError):
                if rest.startswith("["):  # unquoted flow list: [Bad, Good]
                    return [x.strip().strip("'\"") for x in rest.strip("[]").split(",") if x.strip()]
                return rest.strip("'\"")
        block = []
        for sub in lines[i + 1:]:
            if not sub.strip():
                continue
            if not sub[0].isspace():
                break
            item = sub.strip()
            if item.startswith("- "):
                block.append(item[2:].strip().strip("'\""))
            elif ":" in item:
                block.append(item.split(":", 1)[1].strip().strip("'\""))
        return block
    return None


def class_names(dataset: Path) -> list[str]:
    for name in ("data.yaml", "data.yml"):
        for f in [dataset / name, *dataset.glob(f"*/{name}")]:
            if f.is_file():
                names = yaml_value(f.read_text(encoding="utf-8"), "names")
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names)]
                if names:
                    return [str(n) for n in names]
    raise SystemExit(f"No data.yaml with class names in {dataset}")


def normalise_label(name: str) -> str:
    n = name.strip().lower().replace(" ", "_").replace("-", "_")
    return "good" if n.startswith("good") else n


def source_of(stem: str) -> str:
    """Roboflow: IMG_0012_jpg.rf.3f9a... -> IMG_0012_jpg"""
    return stem.split(".rf.")[0]


def parse_label_file(path: Path, kpt_order: list[str]):
    """Largest box of one YOLO label file -> (class id, {point: (x, y)}) or None."""
    best = None
    for line in path.read_text(encoding="utf-8").splitlines():
        vals = line.split()
        if len(vals) < 5:
            continue
        cls, (_, _, w, h) = int(float(vals[0])), map(float, vals[1:5])
        if best is None or w * h > best[0]:
            best = (w * h, cls, [float(v) for v in vals[5:]])
    if best is None:
        return None
    _, cls, extra = best
    pts = {}
    if extra and kpt_order:
        dims = len(extra) // len(kpt_order)
        if dims in (2, 3):
            for j, name in enumerate(kpt_order):
                x, y = extra[j * dims], extra[j * dims + 1]
                visible = extra[j * dims + 2] > 0 if dims == 3 else (x > 0 or y > 0)
                if visible and name in REF_NAMES:
                    pts[REF_NAMES[name]] = (x, y)
    return cls, pts


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXT:
        for cand in (images_dir / f"{stem}{ext}", images_dir / f"{stem}{ext.upper()}"):
            if cand.is_file():
                return cand
    return None


def convert(dataset: Path, out: Path, kpt_order: list[str], keep_copies: bool = False) -> dict:
    names = class_names(dataset)
    rows, seen, missing, conflicts = [], {}, 0, 0
    for labels_dir in sorted(p for p in dataset.rglob("labels") if p.is_dir()):
        images_dir = labels_dir.parent / "images"
        for txt in sorted(labels_dir.glob("*.txt")):
            parsed = parse_label_file(txt, kpt_order)
            img = find_image(images_dir, txt.stem)
            if parsed is None or img is None:
                missing += 1
                continue
            cls, pts = parsed
            label = normalise_label(names[cls]) if cls < len(names) else str(cls)
            src = source_of(txt.stem)
            if src in seen:
                conflicts += seen[src] != label
                if not keep_copies:
                    continue
            seen.setdefault(src, label)
            row = {"path": os.path.relpath(img, out.parent).replace(os.sep, "/"),
                   "label": label, "subject": src}
            for k in ("ear", "sh", "hip"):
                if k in pts:
                    row[f"ref_{k}_x"], row[f"ref_{k}_y"] = f"{pts[k][0]:.5f}", f"{pts[k][1]:.5f}"
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["path", "label", "subject", "ref_ear_x", "ref_ear_y", "ref_sh_x", "ref_sh_y",
            "ref_hip_x", "ref_hip_y"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return {"rows": len(rows), "labels": dict(Counter(r["label"] for r in rows)),
            "with_keypoints": sum("ref_hip_x" in r and "ref_ear_x" in r for r in rows),
            "skipped_no_image_or_box": missing, "copies_with_other_label": conflicts,
            "class_names": names}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="folder holding data.yaml")
    ap.add_argument("--out", type=Path, required=True, help="labels.csv to write")
    ap.add_argument("--kpt-order", default="hip,shoulder,ear",
                    help="keypoint names in the order the label files list them "
                         "(default hip,shoulder,ear, the Kaggle side-view 3-keypoint set)")
    ap.add_argument("--keep-copies", action="store_true",
                    help="keep every augmented copy of a photo instead of the first one")
    a = ap.parse_args(argv)
    order = [k.strip().lower() for k in a.kpt_order.split(",") if k.strip()]
    summary = convert(a.dataset, a.out, order, a.keep_copies)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"Saved {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
