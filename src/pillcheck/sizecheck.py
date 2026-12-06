"""Pill-size plausibility check.

The classifier sees every pill rescaled to the same square, so it cannot use physical size, which is
exactly what separates look-alike white round tablets (e.g. olmesartan 20 mg vs allopurinol 100 mg).
With a camera at a FIXED height, a pill's size in pixels is a real feature. This module stores, for
each pill type that was photographed by the team, the range of sizes seen in training, and flags a
pill whose measured size does not fit the name the classifier gave it.

Size = the longer side of the detector box, in pixels, after the photo has been downscaled to
`max_image_side` (2000 px, the same as the app and 01a_crop_own_pills.py).

Only valid when photos are taken with the same camera setup as the training photos (same height and
resolution). Pill types without a profile (the ePillID/US types: their photos have no physical scale)
are never size-checked.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

Profiles = Dict[str, Dict[str, float]]   # class_key -> {"lo", "hi", "median", "n"}


def box_size(box: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return float(max(x2 - x1, y2 - y1))


def size_from_crop_shape(h: int, w: int, pad: float) -> float:
    """Crops are the detector box plus `pad` of the box on every side -> recover the box size."""
    return float(max(h, w)) / (1.0 + 2.0 * pad)


def build_profiles(sizes_by_class: Dict[str, list], q_lo: float = 0.02, q_hi: float = 0.98,
                   min_n: int = 10) -> Profiles:
    out: Profiles = {}
    for k, v in sizes_by_class.items():
        v = np.asarray(v, dtype=float)
        if len(v) < min_n:
            continue
        out[k] = {"lo": float(np.quantile(v, q_lo)), "hi": float(np.quantile(v, q_hi)),
                  "median": float(np.median(v)), "n": int(len(v))}
    return out


def size_fits(size: float, profile: Dict[str, float], tolerance: float) -> bool:
    return profile["lo"] * (1.0 - tolerance) <= size <= profile["hi"] * (1.0 + tolerance)


def check(class_key: str, size: float, profiles: Optional[Profiles], tolerance: float) -> Optional[bool]:
    """True = size fits, False = does not fit, None = no profile for this pill type (not checked)."""
    if not profiles or class_key not in profiles:
        return None
    return size_fits(size, profiles[class_key], tolerance)


def save_profiles(path: Path, profiles: Profiles, tolerance: float, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tolerance": tolerance, "meta": meta, "profiles": profiles}, indent=2))


def load_profiles(path: str | Path) -> Tuple[Profiles, Optional[float]]:
    data = json.loads(Path(path).read_text())
    return data.get("profiles", {}), data.get("tolerance")
