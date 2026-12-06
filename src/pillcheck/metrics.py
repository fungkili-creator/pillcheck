"""Evaluation metrics from plan Sections 6.1, 6.2 and 6.3."""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np

TARGETS = {
    "count_mae": ("<", 1.0, "Counting mean absolute error (pills/image)"),
    "classification_accuracy": (">=", 0.85, "Classification accuracy (>=10 drug types)"),
    "mismatch_detection_rate": (">=", 0.90, "Mismatch detection rate"),
    "false_alarm_rate": ("report", None, "False alarm rate (lower is better)"),
}


def count_mae(true_counts: Iterable[int], pred_counts: Iterable[int]) -> float:
    t, p = np.asarray(list(true_counts), float), np.asarray(list(pred_counts), float)
    return float(np.mean(np.abs(t - p))) if len(t) else float("nan")


def mismatch_detection_rate(has_mismatch: Sequence[bool], flagged: Sequence[bool]) -> float:
    """Correctly flagged mismatched trays / total mismatched trays."""
    hm, fl = np.asarray(has_mismatch, bool), np.asarray(flagged, bool)
    n = hm.sum()
    return float((hm & fl).sum() / n) if n else float("nan")


def false_alarm_rate(has_mismatch: Sequence[bool], flagged: Sequence[bool]) -> float:
    """Matching trays incorrectly flagged / total matching trays."""
    hm, fl = np.asarray(has_mismatch, bool), np.asarray(flagged, bool)
    n = (~hm).sum()
    return float((~hm & fl).sum() / n) if n else float("nan")


def selective_accuracy(y_true: Sequence[str], y_pred: Sequence[str], conf: Sequence[float], threshold: float) -> Dict:
    """Accuracy on predictions the system accepts (conf >= threshold) and the fraction accepted."""
    y_true, y_pred, conf = np.asarray(y_true), np.asarray(y_pred), np.asarray(conf, float)
    keep = conf >= threshold
    return {
        "threshold": float(threshold),
        "coverage": float(keep.mean()) if len(keep) else float("nan"),
        "accepted_accuracy": float((y_true[keep] == y_pred[keep]).mean()) if keep.any() else float("nan"),
        "wrong_and_accepted": int(((y_true != y_pred) & keep).sum()),
    }


def target_check(name: str, value: Optional[float]) -> str:
    op, target, _ = TARGETS[name]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not measured"
    if op == "report":
        return "reported"
    ok = value < target if op == "<" else value >= target
    return "MET" if ok else "NOT MET"
