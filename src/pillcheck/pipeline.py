"""Detect -> crop -> classify -> verify, plus drawing the annotated result image."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .lookup import DrugLookup
from .results import Detection, PillStatus, TrayResult
from .verify import verify_tray

# BGR colours
STATUS_COLOURS = {
    PillStatus.MATCH: (60, 170, 40),       # green
    PillStatus.MISMATCH: (40, 40, 220),    # red
    PillStatus.UNCERTAIN: (0, 165, 255),   # orange
}


def crop_boxes(image_bgr: np.ndarray, detections: List[Detection], pad: float = 0.1) -> List[np.ndarray]:
    h, w = image_bgr.shape[:2]
    crops = []
    for d in detections:
        x1, y1, x2, y2 = d.box
        bw, bh = x2 - x1, y2 - y1
        x1, y1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
        x2, y2 = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
        crop = image_bgr[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
        crops.append(crop.copy())
    return crops


def resize_max_side(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return image_bgr
    return cv2.resize(image_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def gray_world(image_bgr: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale each colour channel to the same mean. Removes a strong colour cast
    (e.g. a red background tinting white tablets); can shift the colour of a tray filled with one coloured pill."""
    f = image_bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def annotate(image_bgr: np.ndarray, result: TrayResult) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thick = max(2, round(max(h, w) / 500))
    font_scale = max(0.5, max(h, w) / 1400)
    for p in result.pills:
        colour = STATUS_COLOURS[p.status]
        x1, y1, x2, y2 = (int(v) for v in p.detection.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        label = str(p.index)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 4, ty), colour, -1)
        cv2.putText(out, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return out


@dataclass
class PipelineOutput:
    result: TrayResult
    annotated_bgr: np.ndarray
    crops: List[np.ndarray]


class PillCheckPipeline:
    def __init__(self, detector, classifier, lookup: Optional[DrugLookup] = None,
                 conf_threshold: float = 0.7, margin_threshold: float = 0.0, crop_padding: float = 0.1,
                 max_image_side: int = 2000, novelty_threshold: Optional[float] = None,
                 tray_consistency_threshold: Optional[float] = None,
                 size_profiles: Optional[dict] = None, size_tolerance: float = 0.05,
                 full_res_crops: bool = False, colour_correction: bool = False):
        self.detector, self.classifier = detector, classifier
        self.lookup = lookup or DrugLookup()
        self.conf_threshold, self.margin_threshold = conf_threshold, margin_threshold
        self.crop_padding, self.max_image_side = crop_padding, max_image_side
        self.novelty_threshold = novelty_threshold
        self.tray_consistency_threshold = tray_consistency_threshold
        self.size_profiles, self.size_tolerance = size_profiles, size_tolerance
        self.full_res_crops, self.colour_correction = full_res_crops, colour_correction

    @property
    def class_keys(self) -> List[str]:
        return list(self.classifier.class_keys)

    def run(self, image_bgr: np.ndarray, expected_class: Optional[str] = None,
            det_conf: Optional[float] = None) -> PipelineOutput:
        original = gray_world(image_bgr) if self.colour_correction else image_bgr
        image_bgr = resize_max_side(original, self.max_image_side)
        detections = self.detector.detect(image_bgr, conf=det_conf)
        # Detect on the downscaled photo (what the detector was trained for), but cut each pill out of the
        # FULL-resolution photo: a 4032-px phone photo would otherwise give pills of ~100-200 px, about half
        # the resolution of the training crops, and the imprint detail is lost.
        scale = original.shape[1] / image_bgr.shape[1]
        if self.full_res_crops and scale > 1.0 + 1e-6:
            full = [Detection(tuple(v * scale for v in d.box), d.det_conf) for d in detections]
            crops = crop_boxes(original, full, self.crop_padding)
        else:
            crops = crop_boxes(image_bgr, detections, self.crop_padding)
        classifications = self.classifier.classify(crops) if crops else []
        result = verify_tray(detections, classifications, expected_class=expected_class,
                             conf_threshold=self.conf_threshold, margin_threshold=self.margin_threshold,
                             novelty_threshold=self.novelty_threshold,
                             tray_consistency_threshold=self.tray_consistency_threshold, describe=self.lookup.describe,
                             size_profiles=self.size_profiles, size_tolerance=self.size_tolerance)
        return PipelineOutput(result, annotate(image_bgr, result), crops)


def build_pipeline(cfg: dict, demo: Optional[bool] = None) -> Tuple[PillCheckPipeline, bool]:
    """Build the real pipeline from config. Falls back to demo mode when weights are missing
    (demo=None) or when demo=True. Returns (pipeline, is_demo)."""
    from .classifier import DemoClassifier
    from .detector import ContourPillDetector

    det_w, cls_w = Path(cfg["paths"]["detector_weights"]), Path(cfg["paths"]["classifier_weights"])
    use_demo = demo if demo is not None else not (det_w.exists() and cls_w.exists())
    c = cfg["classification"]
    if use_demo:
        detector = ContourPillDetector()
        classifier = DemoClassifier()
        lookup = DrugLookup(DemoClassifier.lookup_table())
    else:
        from .classifier import PillClassifier
        from .detector import YoloPillDetector

        d = cfg["detection"]
        detector = YoloPillDetector(str(det_w), conf=d["conf_threshold"], iou=d["iou_threshold"],
                                    imgsz=d["imgsz"], max_det=d["max_det"], device=d.get("device"),
                                    contain_thr=d.get("containment_threshold", 0.8))
        classifier = PillClassifier(str(cls_w), device=c.get("device"), batch_size=c["batch_size"])
        lookup = DrugLookup.from_csv(cfg["paths"]["lookup_csv"])
    size_profiles, size_tol = None, float(c.get("size_tolerance", 0.05))
    sp = cfg["paths"].get("size_profiles")
    if not use_demo and c.get("size_check") and sp and Path(sp).exists():
        from .sizecheck import load_profiles

        size_profiles, saved_tol = load_profiles(sp)
        if c.get("size_tolerance") is None and saved_tol is not None:
            size_tol = float(saved_tol)
    # the tuned threshold belongs to the trained model; the demo colour classifier uses a fixed 0.5
    pipe = PillCheckPipeline(detector, classifier, lookup, conf_threshold=0.5 if use_demo else c["conf_threshold"],
                             margin_threshold=c.get("margin_threshold", 0.0), crop_padding=c["crop_padding"],
                             max_image_side=cfg.get("app", {}).get("max_image_side", 2000),
                             full_res_crops=cfg.get("app", {}).get("full_res_crops", False),
                             colour_correction=cfg.get("app", {}).get("colour_correction", False),
                             novelty_threshold=None if use_demo else c.get("novelty_threshold"),
                             tray_consistency_threshold=None if use_demo else c.get("tray_consistency_threshold"),
                             size_profiles=size_profiles, size_tolerance=size_tol)
    return pipe, use_demo
