"""Classical baseline carried over from Assignment 2 (pill_pipeline.ipynb).

That notebook identified pills by colour and shape: pixels were described in L*a*b* colour space,
each pill region by its area, aspect ratio, solidity and mean L*a*b*, and a k-nearest-neighbour
classifier assigned the type. Here the same idea is applied to single-pill crops so it can be
compared directly with the CNNs on the same ePillID splits:

  1. separate pill from background (colour distance from the border colour, as in the notebook)
  2. describe the pill: median L*, a*, b*; spread of a*, b*; aspect ratio; solidity;
     plus a coarse 4x4 a*b* colour histogram
  3. standardise features and classify with k-NN (distance-weighted)

It has no notion of imprint text, which is the main thing the CNNs can learn on top of colour/shape.
"""
from __future__ import annotations

import pickle
from typing import List, Sequence

import cv2
import numpy as np

from .results import Classification


def pill_mask(crop_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, min(h, w) // 12)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist8 = np.clip(dist * 2, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(cv2.GaussianBlur(dist8, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:  # fall back to the central region
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 255, -1)
        return m
    # keep the component closest to the centre, weighted by size
    cy, cx = h / 2, w / 2
    best, best_score = 1, -1e9
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        d = np.hypot(x + bw / 2 - cx, y + bh / 2 - cy) / max(h, w)
        score = area / (h * w) - d
        if score > best_score:
            best, best_score = i, score
    return np.where(lab_img == best, 255, 0).astype(np.uint8)


def features(crop_bgr: np.ndarray) -> np.ndarray:
    crop = cv2.resize(crop_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    m = pill_mask(crop)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[m > 0]
    if len(px) < 20:
        px = lab.reshape(-1, 3)
    L, a, b = px[:, 0] * 100 / 255, px[:, 1] - 128, px[:, 2] - 128
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aspect, solidity = 1.0, 1.0
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if len(c) >= 5:
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            aspect = max(w, h) / max(1.0, min(w, h))
        hull = cv2.contourArea(cv2.convexHull(c))
        solidity = cv2.contourArea(c) / hull if hull > 0 else 1.0
    hist, _, _ = np.histogram2d(a, b, bins=4, range=[[-60, 60], [-60, 60]])
    hist = hist.ravel() / max(1, hist.sum())
    return np.concatenate([[np.median(L), np.median(a), np.median(b), a.std(), b.std(), aspect, solidity],
                           hist * 10]).astype(np.float32)


class ColourShapeKNN:
    def __init__(self, k: int = 3):
        self.k = k

    def fit(self, crops: Sequence[np.ndarray], labels: Sequence[str]) -> "ColourShapeKNN":
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = np.stack([features(c) for c in crops])
        self.model = make_pipeline(StandardScaler(),
                                   KNeighborsClassifier(n_neighbors=min(self.k, len(X)), weights="distance"))
        self.model.fit(X, list(labels))
        self.class_keys = list(self.model.classes_)
        return self

    def predict_proba(self, crops: List[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.class_keys)))
        return self.model.predict_proba(np.stack([features(c) for c in crops]))

    def classify(self, crops: List[np.ndarray]) -> List[Classification]:
        from .classifier import _to_classifications

        return _to_classifications(self.predict_proba(crops), self.class_keys)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"k": self.k, "model": self.model, "class_keys": self.class_keys}, f)

    @classmethod
    def load(cls, path) -> "ColourShapeKNN":
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(d["k"])
        obj.model, obj.class_keys = d["model"], d["class_keys"]
        return obj
