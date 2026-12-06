"""Synthetic stand-ins for the real datasets, used only by the tests and the smoke run."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

COLOURS_RGB = {
    "white": (235, 235, 230), "yellow": (230, 200, 60), "orange": (235, 130, 40), "pink": (230, 140, 170),
    "blue": (80, 120, 210), "red": (190, 40, 40), "green": (70, 160, 90),
}


def draw_pill(img, cx, cy, r, colour_rgb, elongated=False, angle=0.0):
    bgr = tuple(int(c) for c in colour_rgb[::-1])
    axes = (int(r * 1.7), int(r)) if elongated else (int(r), int(r))
    cv2.ellipse(img, (int(cx), int(cy)), axes, angle, 0, 360, bgr, -1, cv2.LINE_AA)
    shade = tuple(int(c * 0.8) for c in bgr)
    cv2.ellipse(img, (int(cx), int(cy)), axes, angle, 0, 360, shade, 2, cv2.LINE_AA)
    return axes


def make_tray(colours, size=(640, 800), seed=0, background=(40, 40, 45), radius=24):
    """Return (bgr_image, list_of_boxes) with one non-overlapping pill per entry in `colours`."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), background[::-1], np.uint8)
    img = cv2.add(img, rng.integers(0, 6, img.shape, dtype=np.uint8))
    boxes, centres = [], []
    for name in colours:
        for _ in range(500):
            cx, cy = rng.uniform(radius * 2.5, w - radius * 2.5), rng.uniform(radius * 2.5, h - radius * 2.5)
            if all((cx - x) ** 2 + (cy - y) ** 2 > (radius * 4.2) ** 2 for x, y in centres):
                break
        centres.append((cx, cy))
        elong = name in ("red", "green")
        ang = float(rng.uniform(0, 180)) if elong else 0.0
        ax = draw_pill(img, cx, cy, radius, COLOURS_RGB[name], elong, ang)
        ext = max(ax)
        boxes.append((cx - ext, cy - ext, cx + ext, cy + ext))
    return img, boxes


def write_fake_epillid(root: Path, classes=("101", "202", "303", "404"), n_cons=5, seed=0):
    """Mimic the ePillID_data layout: folds/.../base/*_all.csv + classification_data images."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    names = list(COLOURS_RGB)
    rows = []
    for ci, c in enumerate(classes):
        colour = COLOURS_RGB[names[ci % len(names)]]
        for is_ref, n in ((True, 2), (False, n_cons)):
            for k in range(n):
                sub = "dr_224" if is_ref else "dc_224"
                rel = f"segmented/{sub}/{c}_{int(is_ref)}_{k}.jpg"
                p = root / "classification_data" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                img = np.full((224, 224, 3), rng.integers(20, 90), np.uint8)
                jitter = rng.integers(-15, 15, 3)
                draw_pill(img, 112, 112, 70, np.clip(np.array(colour) + jitter, 0, 255), elongated=ci % 2 == 1)
                cv2.imwrite(str(p), img)
                rows.append({"images": p.name, "image_path": rel, "pilltype_id": c, "is_ref": is_ref,
                             "is_front": k % 2 == 0, "label_code_id": 93 + ci, "prod_code_id": 58 + ci,
                             "is_new": False})
    folds = root / "folds" / "pilltypeid_nih_sidelbls0.01_metric_5folds" / "base"
    folds.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folds / "pilltypeid_nih_sidelbls0.01_metric_5folds_all.csv", index=False)
    return root


def write_fake_yolo_dataset(root: Path, n_train=12, n_val=4, seed=0):
    rng = np.random.default_rng(seed)
    names = list(COLOURS_RGB)
    for split, n in (("train", n_train), ("valid", n_val)):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            k = int(rng.integers(3, 12))
            img, boxes = make_tray([names[int(j)] for j in rng.integers(0, len(names), k)], size=(320, 320),
                                   seed=seed * 1000 + i, radius=12)
            cv2.imwrite(str(root / split / "images" / f"{i}.jpg"), img)
            h, w = img.shape[:2]
            lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                     for x1, y1, x2, y2 in boxes]
            (root / split / "labels" / f"{i}.txt").write_text("\n".join(lines) + "\n")
    return root
