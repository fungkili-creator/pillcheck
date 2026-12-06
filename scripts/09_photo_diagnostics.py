#!/usr/bin/env python3
"""Why are real tray photos 'Uncertain'? Per-pill diagnostics on the annotated test photos.

For every photo in test_trays/annotations.csv that has an expected_class (single-drug trays), run the
pipeline in 4 variants and report, per photo:
  best_guess_ok   share of pills whose top-1 prediction is the expected drug (ignoring 'Uncertain')
  conf / unfam    median classifier confidence and median unfamiliarity (novelty distance)
  named_ok/named_wrong   pills actually named by the app (passed the 'Uncertain' rules)
Variants
  crops 2000px / full-res    pills cut from the downscaled photo vs from the full-resolution photo
  colour as-is / gray-world  photo used as taken vs. colour-corrected (gray-world white balance:
                             each colour channel scaled to the same mean -> removes a strong colour cast,
                             e.g. a red background tinting white tablets)

Nothing is trained or changed; config.yaml is not modified.

Usage:  python scripts/09_photo_diagnostics.py            -> reports/photo_diagnostics.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pillcheck.config import load_config  # noqa: E402
from pillcheck.pipeline import build_pipeline  # noqa: E402


def gray_world(img_bgr: np.ndarray) -> np.ndarray:
    f = img_bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default=str(ROOT / "test_trays" / "annotations.csv"))
    ap.add_argument("--images", default=str(ROOT / "test_trays" / "images"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "photo_diagnostics.csv"))
    args = ap.parse_args()

    cfg = load_config()
    pipe, is_demo = build_pipeline(cfg)
    if is_demo:
        sys.exit("Trained models not found (demo mode) -- run from the project with models/ in place.")
    ann = pd.read_csv(args.annotations, dtype=str).fillna("")
    ann = ann[ann["expected_class"] != ""]
    if ann.empty:
        sys.exit("No photos with an expected_class in annotations.csv.")

    rows = []
    for _, a in ann.iterrows():
        img = cv2.imread(str(Path(args.images) / a["image"]))
        if img is None:
            print("cannot read", a["image"])
            continue
        exp = a["expected_class"]
        for colour, im in (("as-is", img), ("gray-world", gray_world(img))):
            for full in (False, True):
                pipe.full_res_crops = full
                res = pipe.run(im, expected_class=exp).result
                top = [p.classification.class_key for p in res.pills]
                conf = [p.classification.confidence for p in res.pills]
                nov = [p.classification.novelty for p in res.pills]
                named = [p.status.value != "uncertain" for p in res.pills]
                ok = [t == exp for t in top]
                rows.append({
                    "image": a["image"], "expected": pipe.lookup.label(exp), "colour": colour,
                    "crops": "full-res" if full else "2000px", "pills": len(top),
                    "best_guess_ok": float(np.mean(ok)) if ok else np.nan,
                    "conf": float(np.median(conf)) if conf else np.nan,
                    "unfam": float(np.median(nov)) if nov else np.nan,
                    "named_ok": int(sum(n and o for n, o in zip(named, ok))),
                    "named_wrong": int(sum(n and not o for n, o in zip(named, ok))),
                    "top_wrong_guess": (pd.Series([pipe.lookup.label(t) for t, o in zip(top, ok) if not o])
                                        .value_counts().head(1).to_dict() or ""),
                })
                print(f"{a['image']:<16} {colour:<10} {rows[-1]['crops']:<8} best-guess ok "
                      f"{rows[-1]['best_guess_ok']:.0%}  conf {rows[-1]['conf']:.2f}  unfam {rows[-1]['unfam']:.2f}  "
                      f"named ok/wrong {rows[-1]['named_ok']}/{rows[-1]['named_wrong']}")
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\nSummary over all photos (pill-weighted):")
    g = df.assign(ok_n=df["best_guess_ok"] * df["pills"]).groupby(["colour", "crops"])
    summ = pd.DataFrame({"pills": g["pills"].sum(), "best_guess_ok": g["ok_n"].sum() / g["pills"].sum(),
                         "median_conf": g["conf"].median(), "median_unfam": g["unfam"].median(),
                         "named_ok": g["named_ok"].sum(), "named_wrong": g["named_wrong"].sum()})
    print(summ.round(3).to_string())
    print(f"\n(unfamiliarity limit in config: {cfg['classification'].get('novelty_threshold')}; "
          f"confidence limit: {cfg['classification']['conf_threshold']})  -> {args.out}")


if __name__ == "__main__":
    main()
