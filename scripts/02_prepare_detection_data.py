#!/usr/bin/env python3
"""Week 1 -- index the Kaggle "Pills Detection Dataset" (YOLO format) and write data.yaml.

The Kaggle dataset ships train and validation splits only. Validation is used for early
stopping, so for an honest counting-error estimate we carve a held-out test split out of
train (--test-frac, default 10%). Nothing is copied: Ultralytics accepts .txt lists of image
paths and finds each label by swapping /images/ for /labels/ in the path.

Usage
-----
python scripts/02_prepare_detection_data.py --src /content/pills-detection-dataset

Outputs (default: data/detection/)
  train.txt / val.txt / test.txt   image lists
  data.yaml                        Ultralytics dataset config (1 class: pill)
  stats.json, pills_per_image.png  dataset statistics for the report
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
                 "test": "test", "testing": "test"}


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def find_split_dirs(src: Path) -> dict:
    """Find every 'images' folder that has a sibling 'labels' folder and name its split."""
    found = {}
    for dirpath, dirnames, _ in os.walk(src):
        if "images" in dirnames and "labels" in dirnames:
            d = Path(dirpath)
            name = SPLIT_ALIASES.get(d.name.lower())
            found.setdefault(name or d.name, []).append(d / "images")
        # layout images/train + labels/train
        if Path(dirpath).name == "images":
            for sub in dirnames:
                if (Path(dirpath).parent / "labels" / sub).is_dir() and sub.lower() in SPLIT_ALIASES:
                    found.setdefault(SPLIT_ALIASES[sub.lower()], []).append(Path(dirpath) / sub)
    return found


def list_images(dirs) -> list[Path]:
    out = []
    for d in dirs:
        out += [p for p in sorted(Path(d).rglob("*")) if p.suffix.lower() in IMG_EXT]
    return out


def count_instances(img: Path) -> int:
    lp = label_path(img)
    if not lp.exists():
        return 0
    return sum(1 for line in lp.read_text().splitlines() if line.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="downloaded Kaggle dataset folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "detection"))
    ap.add_argument("--test-frac", type=float, default=0.10, help="fraction of train held out as test (0 = none)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src).resolve(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = find_split_dirs(src)
    print("Found split folders:", {k: [str(p) for p in v] for k, v in dirs.items()})
    if "train" not in dirs:
        raise SystemExit("No train split found (expected .../train/images + .../train/labels).")

    splits = {k: list_images(v) for k, v in dirs.items() if k in ("train", "val", "test")}
    if "val" not in splits:
        raise SystemExit("No validation split found (valid/ or val/).")
    if "test" not in splits and args.test_frac > 0:
        random.Random(args.seed).shuffle(splits["train"])
        n_test = int(len(splits["train"]) * args.test_frac)
        splits["test"], splits["train"] = splits["train"][:n_test], splits["train"][n_test:]
        print(f"Held out {n_test} train images as the test split.")

    stats = {}
    for name, imgs in splits.items():
        (out / f"{name}.txt").write_text("\n".join(str(p) for p in imgs) + "\n")
        counts = [count_instances(p) for p in imgs]
        stats[name] = {
            "images": len(imgs),
            "instances": int(sum(counts)),
            "images_without_pills": int(sum(c == 0 for c in counts)),
            "pills_per_image_mean": round(sum(counts) / max(1, len(counts)), 2),
            "pills_per_image_max": int(max(counts) if counts else 0),
        }
        stats[name]["_counts"] = counts

    yaml_lines = [f"path: {out.resolve()}", "train: train.txt", "val: val.txt"]
    if "test" in splits:
        yaml_lines.append("test: test.txt")
    yaml_lines += ["names:", "  0: pill", ""]
    (out / "data.yaml").write_text("\n".join(yaml_lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for name in ["train", "val", "test"]:
            if name in stats:
                ax.hist(stats[name]["_counts"], bins=range(0, max(stats[name]["_counts"] + [1]) + 2),
                        alpha=0.55, label=name, density=True)
        ax.set_xlabel("pills per image")
        ax.set_ylabel("fraction of images")
        ax.set_title("Dataset A -- pills per image")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "pills_per_image.png", dpi=150)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)

    for s in stats.values():
        s.pop("_counts")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"data.yaml -> {out/'data.yaml'}")


if __name__ == "__main__":
    main()
