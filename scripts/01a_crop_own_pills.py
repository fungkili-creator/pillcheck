#!/usr/bin/env python3
"""Cut single-pill crops out of the team's own photos, ready to be added as new pill types.

Input  (default data/own_pills/)
  own_pills.csv        one row per pill type: folder, class_key, din, drug_name, ... (registry)
  <folder>/*.jpg       photos of ONE pill type per folder:
      * close-ups named *_PART_1_OF_2_* (front) / *_PART_2_OF_2_* (back)
          -> used as the 2 "reference" images, like ePillID's studio photos (copied, not cropped)
      * every other photo (one pill or several pills of the SAME type)
          -> the YOLO detector finds each pill and saves one crop per pill, padded exactly like
             the app does before classifying (crop_padding in configs/config.yaml)

Output
  <own_dir>/crops/<class_key>/*.jpg      crops (this folder is rebuilt on every run)
  <own_dir>/own_crops.csv                image_path, class_key, is_ref, is_front, source_photo
  <own_dir>/crops/_overview.jpg          a few crops per pill type -- LOOK AT IT before training

Crops from the same SCENE share a `group` (scene3_1.jpg, scene3_2.jpg -> "scene3"; other names: the
photo itself), so 01_prepare_epillid.py keeps a whole scene in one fold. Otherwise photos with the
same background and light would sit in both train and test and the test would be too easy.
Pills cut off by the photo edge are skipped (a half pill is a bad training image).

Usage
-----
python scripts/01a_crop_own_pills.py
python scripts/01a_crop_own_pills.py --own-dir data/own_pills --conf 0.5
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ref_side(name: str):
    """'..._PART_1_OF_2_...' -> True (front), '..._PART_2_OF_2_...' -> False (back), else None."""
    n = name.upper()
    if "_PART_1_OF_" in n:
        return True
    if "_PART_2_OF_" in n:
        return False
    return None


def scene_group(name: str) -> str:
    """'scene3_2.jpg' / 'Scene3_2.jpg' -> 'scene3'; any other name -> the file name without extension."""
    m = re.match(r"(?i)^(scene\s*\d+)", Path(name).stem)
    return m.group(1).lower().replace(" ", "") if m else Path(name).stem


def touches_edge(box, w: int, h: int, margin: int = 3) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= w - 1 - margin or y2 >= h - 1 - margin


def resize_max(img, max_side: int):
    import cv2

    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def overview(rows: pd.DataFrame, path: Path, per_class: int = 12, size: int = 96):
    import cv2

    lines = []
    for ck, g in rows.groupby("class_key", sort=True):
        tiles = []
        for p in g["image_path"].head(per_class):
            im = cv2.imread(p)
            if im is None:
                continue
            h, w = im.shape[:2]
            s = size / max(h, w)
            im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))))
            tile = np.full((size, size, 3), 255, np.uint8)
            y0, x0 = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
            tile[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            tiles.append(tile)
        tiles += [np.full((size, size, 3), 255, np.uint8)] * (per_class - len(tiles))
        label = np.full((size, 220, 3), 255, np.uint8)
        cv2.putText(label, ck, (4, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(label, f"{len(g)} images", (4, size // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
        lines.append(np.hstack([label] + tiles))
    if lines:
        cv2.imwrite(str(path), np.vstack(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--own-dir", default=str(ROOT / "data" / "own_pills"))
    ap.add_argument("--config", default=None, help="defaults to configs/config.yaml")
    ap.add_argument("--conf", type=float, default=None,
                    help="detector confidence for cropping (default: detection.conf_threshold from config, "
                         "at least 0.5 so that only clear pills become training images)")
    ap.add_argument("--min-photos", type=int, default=5,
                    help="warn when a pill type has fewer scenes than this (= number of folds)")
    ap.add_argument("--max-side", type=int, default=2000, help="photos are downscaled to this first (like the app)")
    args = ap.parse_args()

    import cv2

    from pillcheck.config import load_config
    from pillcheck.detector import YoloPillDetector
    from pillcheck.pipeline import crop_boxes

    cfg = load_config(args.config)
    own = Path(args.own_dir).resolve()
    reg_path = own / "own_pills.csv"
    if not reg_path.exists():
        sys.exit(f"Missing {reg_path} (columns: folder,class_key,din,drug_name,...).")
    reg = pd.read_csv(reg_path, dtype=str)

    d, c = cfg["detection"], cfg["classification"]
    conf = args.conf if args.conf is not None else max(0.5, float(d["conf_threshold"]))
    det = YoloPillDetector(cfg["paths"]["detector_weights"], conf=conf, iou=d["iou_threshold"], imgsz=d["imgsz"],
                           max_det=d["max_det"], device=d.get("device"),
                           contain_thr=d.get("containment_threshold", 0.8))
    pad = float(c.get("crop_padding", 0.1))
    print(f"Detector {cfg['paths']['detector_weights']} at conf {conf}, crop padding {pad}")

    out_root = own / "crops"
    rows, problems = [], []
    for _, r in reg.iterrows():
        folder, ck = own / str(r["folder"]).strip(), str(r["class_key"]).strip()
        if not folder.is_dir():
            problems.append(f"{ck}: folder {folder} not found")
            continue
        dst = out_root / ck
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)

        files = sorted(p for p in folder.iterdir() if p.is_file())
        skipped = [p.name for p in files if p.suffix.lower() in {".heic", ".heif"}]
        if skipped:
            problems.append(f"{ck}: {len(skipped)} HEIC photo(s) skipped -- export them as JPG: {skipped[:3]}")
        n_photos = n_crops = n_ref = n_edge = 0
        for p in files:
            if p.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(p))
            if img is None:
                problems.append(f"{ck}: could not read {p.name}")
                continue
            side = ref_side(p.name)
            if side is not None:  # close-up -> reference image, used whole
                q = dst / f"ref_{'front' if side else 'back'}_{p.stem}.jpg"
                cv2.imwrite(str(q), resize_max(img, 512), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"image_path": str(q), "class_key": ck, "is_ref": True, "is_front": side,
                             "source_photo": p.name, "group": "closeup"})
                n_ref += 1
                continue
            img = resize_max(img, args.max_side)
            dets = det.detect(img)
            h, w = img.shape[:2]
            whole = [dd for dd in dets if not touches_edge(dd.box, w, h)]
            n_edge += len(dets) - len(whole)
            dets = whole
            if not dets:
                problems.append(f"{ck}: no whole pill found in {p.name} (try --conf 0.3, or retake the photo)")
                continue
            n_photos += 1
            for i, crop in enumerate(crop_boxes(img, dets, pad)):
                q = dst / f"{p.stem}_p{i:02d}.jpg"
                cv2.imwrite(str(q), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"image_path": str(q), "class_key": ck, "is_ref": False, "is_front": np.nan,
                             "source_photo": p.name, "group": scene_group(p.name)})
                n_crops += 1
        n_scenes = len({x["group"] for x in rows if x["class_key"] == ck and not x["is_ref"]})
        print(f"{ck:16s} {str(r.get('drug_name', '')):28s} close-ups {n_ref}, photos {n_photos} "
              f"({n_scenes} scenes) -> {n_crops} crops" + (f", {n_edge} cut-off pill(s) skipped" if n_edge else ""))
        if n_ref != 2:
            problems.append(f"{ck}: expected 2 close-ups (*_PART_1_OF_2_*, *_PART_2_OF_2_*), found {n_ref}")
        if n_scenes < args.min_photos:
            problems.append(f"{ck}: only {n_scenes} scene(s); take at least {args.min_photos} "
                            f"(one fold per scene, otherwise this pill cannot be tested in every fold)")

    man = pd.DataFrame(rows, columns=["image_path", "class_key", "is_ref", "is_front", "source_photo", "group"])
    man.to_csv(own / "own_crops.csv", index=False)
    overview(man, out_root / "_overview.jpg")
    print(f"\n{len(man)} images of {man['class_key'].nunique()} pill types -> {own / 'own_crops.csv'}")
    print(f"Check {out_root / '_overview.jpg'}: every tile should show ONE whole pill of the right type.")
    if problems:
        print("\nPlease check:")
        for m in problems:
            print("  -", m)


if __name__ == "__main__":
    main()
