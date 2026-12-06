#!/usr/bin/env python3
"""Week 2 -- fine-tune YOLOv8-small (COCO-pretrained) on Dataset A and evaluate counting.

Reports (plan Section 6.1): mAP@0.5, mAP@0.5:0.95, precision, recall, and the counting mean
absolute error (MAE) between predicted and true pills per image. The counting MAE is measured
across a sweep of confidence thresholds; the best threshold is suggested for configs/config.yaml.

Usage
-----
python scripts/03_train_detector.py --epochs 50                      # train + evaluate
python scripts/03_train_detector.py --eval-only models/detector/best.pt
Colab T4: yolov8s, imgsz 640, batch 16, ~50 epochs on 10.5k images takes a few hours --
use --fraction 0.3 for a quick first run.

Outputs
  models/detector/best.pt
  reports/detector/metrics.json, count_mae_vs_conf.png, per_image_counts.csv
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# up to 0.95: with a briefly trained model the counting error can still be falling at 0.75
CONF_SWEEP = [round(x, 2) for x in np.arange(0.10, 0.96, 0.05)]


def read_list(data_yaml: Path, split: str) -> list[Path]:
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text())
    base = Path(cfg.get("path", data_yaml.parent))
    entry = cfg.get(split)
    if not entry:
        return []
    p = Path(entry) if Path(entry).is_absolute() else base / entry
    if p.suffix == ".txt":
        return [Path(line) for line in p.read_text().splitlines() if line.strip()]
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in {".jpg", ".jpeg", ".png"})


def true_count(img: Path) -> int:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    lp = Path(*parts).with_suffix(".txt")
    return sum(1 for line in lp.read_text().splitlines() if line.strip()) if lp.exists() else 0


def count_eval(model, images: list[Path], imgsz: int, device, batch: int = 16,
               iou: float = 0.5, contain_thr: float = 0.8) -> pd.DataFrame:
    """Predict once at a low threshold, then count boxes above each threshold in the sweep.

    Uses the same post-processing as the app (agnostic NMS at `iou`, then the containment
    filter applied per threshold), so the threshold chosen here is the one the app should use."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from pillcheck.detector import suppress_contained

    rows = []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        results = model.predict([str(p) for p in chunk], conf=min(CONF_SWEEP), imgsz=imgsz, device=device,
                                verbose=False, max_det=500, iou=iou, agnostic_nms=True)
        for p, r in zip(chunk, results):
            if r.boxes is not None and len(r.boxes):
                confs = r.boxes.conf.cpu().numpy()
                xyxy = r.boxes.xyxy.cpu().numpy()
            else:
                confs, xyxy = np.array([]), np.zeros((0, 4))
            row = {"image": str(p), "true_count": true_count(p)}
            for c in CONF_SWEEP:
                m = confs >= c
                row[f"pred@{c:.2f}"] = int(len(suppress_contained(xyxy[m], confs[m], contain_thr)))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "detection" / "data.yaml"))
    ap.add_argument("--model", default="yolov8s.pt", help="COCO-pretrained start point (plan: YOLOv8-small)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of train for quick runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default=str(ROOT / "runs" / "detect"))
    ap.add_argument("--name", default="pillcheck_yolov8s")
    ap.add_argument("--eval-only", help="skip training and evaluate these weights")
    ap.add_argument("--resume", help="continue an interrupted run from its weights/last.pt (e.g. after a Colab disconnect)")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU used when counting (match config.yaml)")
    ap.add_argument("--contain", type=float, default=0.8,
                    help="containment duplicate filter used when counting (match config.yaml; 1.0 = off)")
    ap.add_argument("--max-eval-images", type=int, default=0, help="limit images for the count sweep (0 = all)")
    ap.add_argument("--out-weights", default=str(ROOT / "models" / "detector" / "best.pt"))
    ap.add_argument("--reports", default=str(ROOT / "reports" / "detector"))
    args = ap.parse_args()

    from ultralytics import YOLO

    data = Path(args.data).resolve()
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        weights = Path(args.eval_only)
    elif args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
        weights = Path(model.trainer.best)
        Path(args.out_weights).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(weights, args.out_weights)
    else:
        model = YOLO(args.model)
        model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    patience=args.patience, fraction=args.fraction, device=args.device, workers=args.workers,
                    project=args.project, name=args.name, exist_ok=True,
                    # pills lie at any orientation; flips and rotation are label-preserving
                    fliplr=0.5, flipud=0.5, degrees=90, mosaic=1.0, close_mosaic=10, seed=42)
        weights = Path(model.trainer.best)
        Path(args.out_weights).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(weights, args.out_weights)
        print(f"best weights -> {args.out_weights}")

    model = YOLO(str(weights))
    eval_split = "test" if read_list(data, "test") else "val"
    val = model.val(data=str(data), split=eval_split, imgsz=args.imgsz, device=args.device, verbose=False,
                    project=args.project, name=f"{args.name}_eval", exist_ok=True)
    metrics = {
        "weights": str(weights),
        "eval_split": eval_split,
        "mAP50": float(val.box.map50),
        "mAP50_95": float(val.box.map),
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
    }

    images = read_list(data, eval_split)
    if args.max_eval_images:
        images = images[: args.max_eval_images]
    counts = count_eval(model, images, args.imgsz, args.device, iou=args.iou, contain_thr=args.contain)
    counts.to_csv(reports / "per_image_counts.csv", index=False)
    sweep = {c: float(np.mean(np.abs(counts[f"pred@{c:.2f}"] - counts["true_count"]))) for c in CONF_SWEEP}
    best_conf = min(sweep, key=sweep.get)
    metrics.update({
        "count_mae_by_conf": sweep,
        "best_conf_threshold": best_conf,
        "count_mae": sweep[best_conf],
        "exact_count_rate": float((counts[f"pred@{best_conf:.2f}"] == counts["true_count"]).mean()),
        "n_images_counted": int(len(counts)),
    })
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(list(sweep), list(sweep.values()), marker="o")
        ax.axhline(1.0, ls="--", c="grey", lw=1, label="target MAE < 1")
        ax.set_xlabel("detection confidence threshold")
        ax.set_ylabel("count MAE (pills / image)")
        ax.set_title(f"Counting error on {eval_split} split")
        ax.legend()
        fig.tight_layout()
        fig.savefig(reports / "count_mae_vs_conf.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)

    print(json.dumps({k: v for k, v in metrics.items() if k != "count_mae_by_conf"}, indent=2))
    print(f"\nSet detection.conf_threshold: {best_conf} in configs/config.yaml "
          f"(count MAE {sweep[best_conf]:.3f}; target < 1).")


if __name__ == "__main__":
    main()
