"""Stage 1 -- detect and count pills.

YoloPillDetector     : the real model (YOLOv8-small fine-tuned on Dataset A).
ContourPillDetector  : classical OpenCV fallback used only in demo mode (before the YOLO weights
                       exist) so the web app can be built and tested in parallel with training.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .results import Detection


def suppress_contained(xyxy: np.ndarray, confs: np.ndarray, contain_thr: float = 0.8) -> np.ndarray:
    """Indices of boxes to keep after dropping duplicates that plain NMS misses.

    A small box lying inside a larger box on the same pill has a low IoU with it (e.g. 0.3), so
    IoU-based NMS keeps both and the pill is counted twice. Here a box is dropped when at least
    `contain_thr` of the SMALLER box's area lies inside an already-kept, higher-confidence box.
    Two touching pills overlap only at their edges, so they are not affected.
    """
    if len(xyxy) == 0 or contain_thr is None or contain_thr >= 1:
        return np.arange(len(xyxy))
    order = np.argsort(-confs)
    areas = np.maximum(0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0, xyxy[:, 3] - xyxy[:, 1])
    keep: List[int] = []
    for i in order:
        dup = False
        for j in keep:
            iw = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
            ih = min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1])
            if iw <= 0 or ih <= 0:
                continue
            if iw * ih / max(min(areas[i], areas[j]), 1e-6) >= contain_thr:
                dup = True
                break
        if not dup:
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


class YoloPillDetector:
    def __init__(self, weights: str, conf: float = 0.35, iou: float = 0.5, imgsz: int = 640,
                 max_det: int = 300, device: Optional[str] = None, contain_thr: Optional[float] = 0.8):
        from ultralytics import YOLO  # imported lazily so the rest of the package works without it

        self.model = YOLO(weights)
        self.conf, self.iou, self.imgsz, self.max_det, self.device = conf, iou, imgsz, max_det, device
        self.contain_thr = contain_thr

    def detect(self, image_bgr: np.ndarray, conf: Optional[float] = None) -> List[Detection]:
        res = self.model.predict(
            image_bgr, conf=self.conf if conf is None else conf, iou=self.iou, imgsz=self.imgsz,
            max_det=self.max_det, device=self.device, verbose=False,
            agnostic_nms=True,  # a pill is a pill: never keep two boxes on one pill because of class labels
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        keep = suppress_contained(xyxy, confs, self.contain_thr)
        dets = [Detection(tuple(float(v) for v in xyxy[k]), float(confs[k])) for k in keep]
        return sort_reading_order(dets)


class ContourPillDetector:
    """Demo-only detector: segments pills from a plain, contrasting tray background."""

    def __init__(self, min_area_frac: float = 0.0004, max_area_frac: float = 0.2):
        self.min_area_frac, self.max_area_frac = min_area_frac, max_area_frac

    def detect(self, image_bgr: np.ndarray, conf: Optional[float] = None) -> List[Detection]:
        """Same idea as Assignment 2 (pill_pipeline.ipynb): a pill is anything whose L*a*b* colour is
        far from the tray colour measured at the image border; touching pills are split with a
        distance-transform watershed, separately inside each blob."""
        h, w = image_bgr.shape[:2]
        smooth = cv2.bilateralFilter(image_bgr, 7, 40, 7)
        lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
        b = max(3, min(h, w) // 40)
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        de = np.linalg.norm((lab - bg) * np.array([0.6, 1.0, 1.0], np.float32), axis=2)  # lightness weighted less
        de8 = np.clip(de * 2, 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(de8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        border_de = np.concatenate([de8[:b].ravel(), de8[-b:].ravel(), de8[:, :b].ravel(), de8[:, -b:].ravel()])
        # just above the tray's own texture, so dark / translucent pills that sit close to the tray colour survive
        thr = max(30.0, min(float(otsu), float(np.percentile(border_de, 99)) + 6))
        mask = (de8 > thr).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        # fill holes (glare spots inside pills)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, cnts, -1, 255, -1)

        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        n, comp = cv2.connectedComponents(mask)
        markers = np.zeros((h, w), np.int32)
        nxt = 1
        for c in range(1, n):
            region = comp == c
            d = np.where(region, dist, 0)
            peaks = (d >= 0.6 * d.max()).astype(np.uint8)
            m, plab = cv2.connectedComponents(peaks)
            for j in range(1, m):
                markers[plab == j] = nxt
                nxt += 1
        unknown = (mask > 0) & (markers == 0)
        ws = markers.copy()
        ws[mask == 0] = nxt  # background label
        ws[unknown] = 0
        ws = cv2.watershed(smooth.copy(), ws)
        dets = []
        for lab_id in range(1, nxt):
            ys, xs = np.where(ws == lab_id)
            if len(xs) == 0:
                continue
            area = len(xs) / (h * w)
            if not (self.min_area_frac <= area <= self.max_area_frac):
                continue
            dets.append(Detection((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), 0.5))
        return sort_reading_order(dets)


def sort_reading_order(dets: List[Detection]) -> List[Detection]:
    """Number pills top-to-bottom, left-to-right so the numbers on screen are easy to follow."""
    if not dets:
        return dets
    heights = [d.box[3] - d.box[1] for d in dets]
    row_h = max(float(np.median(heights)), 1.0)
    return sorted(dets, key=lambda d: (round(((d.box[1] + d.box[3]) / 2) / row_h), (d.box[0] + d.box[2]) / 2))
