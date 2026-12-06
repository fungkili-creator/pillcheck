#!/usr/bin/env python3
"""Week 4 -- evaluate the complete system on the team's own unseen tray photos.

Reads test_trays/annotations.csv (one row per photo; see test_trays/README.md) and runs the
full detect -> crop -> classify -> verify pipeline on each photo. Reports against the targets
in plan Section 6.3:

  Counting MAE              < 1 pill per image
  Mismatch detection rate   >= 90% of mismatched trays flagged (Mismatch OR Uncertain)
  False alarm rate          matching trays incorrectly flagged (reported, lower is better)
  Unknown-pill trays        fraction flagged (tests confidence-based rejection, Section 4.3)

Classification accuracy (>= 85%) comes from 04_train_classifier.py's held-out test set; it is
pulled into the summary when reports/classifier/<arch>/metrics.json exists.

Usage
-----
python scripts/07_evaluate_trays.py
python scripts/07_evaluate_trays.py --demo     # dry run of the evaluation code with demo models
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillcheck.config import load_config  # noqa: E402
from pillcheck.metrics import TARGETS, count_mae, false_alarm_rate, mismatch_detection_rate, target_check  # noqa: E402
from pillcheck.pipeline import build_pipeline  # noqa: E402

REQUIRED = ["image", "true_count", "has_mismatch", "scenario"]


def to_bool(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default=str(ROOT / "test_trays" / "annotations.csv"))
    ap.add_argument("--images", default=str(ROOT / "test_trays" / "images"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--arch", default="efficientnet_b0", help="which classifier metrics.json to include")
    ap.add_argument("--demo", action="store_true", help="use the demo detector/classifier")
    ap.add_argument("--no-expected", action="store_true",
                    help="ignore expected_class (evaluate the consistency-only mode)")
    ap.add_argument("--reports", default=str(ROOT / "reports" / "trays"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    pipe, is_demo = build_pipeline(cfg, demo=True if args.demo else None)
    if is_demo and not args.demo:
        raise SystemExit("Trained weights not found (see configs/config.yaml). Train first or pass --demo.")

    ann = pd.read_csv(args.annotations, dtype=str).fillna("")
    missing = [c for c in REQUIRED if c not in ann.columns]
    if missing:
        raise SystemExit(f"annotations.csv is missing columns {missing}")

    out = Path(args.reports)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    rows = []
    for _, a in ann.iterrows():
        path = Path(args.images) / a["image"]
        img = cv2.imread(str(path))
        if img is None:
            print(f"skip (cannot read): {path}")
            continue
        expected = None if args.no_expected else (a.get("expected_class") or None)
        if expected and expected not in pipe.class_keys:
            print(f"WARNING {a['image']}: expected_class {expected!r} is not a model class; treated as none")
            expected = None
        res = pipe.run(img, expected_class=expected)
        cv2.imwrite(str(out / "annotated" / Path(a["image"]).name), res.annotated_bgr)
        r = res.result
        rows.append({
            "image": a["image"], "scenario": a["scenario"], "expected_class": expected or "",
            "true_count": int(a["true_count"]), "pred_count": r.count,
            "count_error": r.count - int(a["true_count"]),
            "has_mismatch": to_bool(a["has_mismatch"]), "status": r.status.value, "flagged": r.flagged,
            "n_mismatch_pills": sum(p.status.value == "mismatch" for p in r.pills),
            "n_uncertain_pills": sum(p.status.value == "uncertain" for p in r.pills),
        })
        print(f"{a['image']:<30} true {a['true_count']:>3} pred {r.count:>3} | {r.status.value}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_tray_results.csv", index=False)
    if df.empty:
        raise SystemExit("No images evaluated.")

    known = df[df["scenario"] != "unknown"]
    unknown = df[df["scenario"] == "unknown"]
    summary = {
        "demo_mode": is_demo,
        "n_trays": int(len(df)),
        "count_mae": count_mae(df["true_count"], df["pred_count"]),
        "exact_count_rate": float((df["count_error"] == 0).mean()),
        "mismatch_detection_rate": mismatch_detection_rate(known["has_mismatch"], known["flagged"]),
        "false_alarm_rate": false_alarm_rate(known["has_mismatch"], known["flagged"]),
        "n_mismatched_trays": int(known["has_mismatch"].sum()),
        "n_matching_trays": int((~known["has_mismatch"]).sum()),
        "unknown_trays_flagged_rate": float(unknown["flagged"].mean()) if len(unknown) else float("nan"),
        "n_unknown_trays": int(len(unknown)),
    }
    cls_metrics = ROOT / "reports" / "classifier" / args.arch / "metrics.json"
    if cls_metrics.exists():
        summary["classification_accuracy"] = json.loads(cls_metrics.read_text()).get("test_accuracy")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = ["| Metric | Target | Result | Status |", "|---|---|---|---|"]
    for key, (op, target, label) in TARGETS.items():
        val = summary.get(key)
        shown = "--" if val is None or (isinstance(val, float) and np.isnan(val)) else (
            f"{val:.3f}" if key == "count_mae" else f"{val:.1%}")
        tgt = "lower is better" if op == "report" else f"{op} {target:.0%}" if target < 1 else f"{op} {target}"
        lines.append(f"| {label} | {tgt} | {shown} | {target_check(key, val)} |")
    lines.append(f"| Unknown-pill trays flagged | (measured) | "
                 f"{'--' if not len(unknown) else f'{summary['unknown_trays_flagged_rate']:.1%}'} | reported |")
    table = "\n".join(lines)
    (out / "summary.md").write_text(f"# PillCheck tray evaluation{' (DEMO MODE)' if is_demo else ''}\n\n"
                                   f"{len(df)} trays ({len(known)} known-medication, {len(unknown)} unknown)\n\n"
                                   f"{table}\n")
    print("\n" + table)
    print(f"\nPer-tray results -> {out/'per_tray_results.csv'}; annotated images -> {out/'annotated'}")


if __name__ == "__main__":
    main()
