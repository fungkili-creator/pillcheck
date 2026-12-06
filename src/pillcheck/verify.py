"""Rule-based verification (plan Section 5).

Order of checks for the tray:
    1. any CONFIDENT pill whose class differs from the reference  -> "Mismatch found -- please verify"
    2. otherwise any LOW-CONFIDENCE pill                            -> "Uncertain identification -- manual verification required"
    3. otherwise                                                    -> "All pills match -- pharmacist verification required"

The reference class is the expected medication chosen by the user. When none is chosen, the
system can only check that its predictions agree with one another, so the reference becomes the
majority class among confident pills (ties broken by summed confidence).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from typing import Callable, List, Optional

from .results import Classification, Detection, PillResult, PillStatus, TrayResult, TrayStatus
from .sizecheck import box_size, check as size_check

MESSAGES = {
    TrayStatus.MATCH: "All pills match -- pharmacist verification required",
    TrayStatus.MISMATCH: "Mismatch found -- please verify",
    TrayStatus.UNCERTAIN: "Uncertain identification -- manual verification required",
    TrayStatus.NO_PILLS: "No pills detected -- check the photo and try again",
}

NO_EXPECTED_NOTE = (
    "No expected medication was selected, so PillCheck only checked that the pills look "
    "consistent with one another. It has not confirmed which medication they are."
)


def is_confident(c: Classification, conf_threshold: float, margin_threshold: float = 0.0,
                 novelty_threshold: Optional[float] = None) -> bool:
    """A pill is named only if the softmax is confident AND (when enabled) its embedding is close
    to a known class -- softmax alone tends to give unfamiliar pills high confidence."""
    ok = c.confidence >= conf_threshold and c.margin >= margin_threshold
    if novelty_threshold is not None:
        ok = ok and c.novelty <= novelty_threshold
    return ok


def _majority_class(classifications: List[Classification]) -> Optional[str]:
    if not classifications:
        return None
    votes = defaultdict(int)
    weight = defaultdict(float)
    for c in classifications:
        votes[c.class_key] += 1
        weight[c.class_key] += c.confidence
    return max(votes, key=lambda k: (votes[k], weight[k]))


def verify_tray(
    detections: List[Detection],
    classifications: List[Classification],
    expected_class: Optional[str] = None,
    conf_threshold: float = 0.7,
    margin_threshold: float = 0.0,
    novelty_threshold: Optional[float] = None,
    describe: Optional[Callable[[str], dict]] = None,
    tray_consistency_threshold: Optional[float] = None,
    size_profiles: Optional[dict] = None,
    size_tolerance: float = 0.05,
) -> TrayResult:
    """Combine per-pill predictions into one tray-level result.

    tray_consistency_threshold: if set, a pill that is NOT confident on its own, but whose top-1 class
    is the reference and whose embedding is within this cosine distance of the confidently identified
    reference pills on the same tray, is accepted as a match. Pills on one tray share lighting and
    camera, so "looks like the other pills of the expected drug on this tray" is strong evidence for a
    same-drug check; a foreign pill stays far from them and stays flagged. Needs >= 2 anchor pills.

    size_profiles: if given ({class_key: {"lo", "hi", ...}}, from 05b_size_check.py), a pill that would be
    named but whose detector-box size does not fit the size range of that pill type (+- size_tolerance)
    becomes UNCERTAIN. Applied last, also to pills accepted by the tray-consistency rule. Pill types
    without a profile are not checked. Only meaningful with the same camera height as the training photos.

    describe(class_key) -> {"drug_name", "active_ingredient", "strength"} is used for display names.
    """
    if len(detections) != len(classifications):
        raise ValueError("detections and classifications must have the same length")
    describe = describe or (lambda k: {"drug_name": k, "active_ingredient": "", "strength": ""})

    confident = [is_confident(c, conf_threshold, margin_threshold, novelty_threshold) for c in classifications]
    reference = expected_class or _majority_class([c for c, ok in zip(classifications, confident) if ok])

    rescued = [False] * len(classifications)
    if tray_consistency_threshold is not None and reference is not None:
        anchors = [c.embedding for c, ok in zip(classifications, confident)
                   if ok and c.class_key == reference and c.embedding is not None]
        if len(anchors) >= 2:
            centre = np.mean(np.stack(anchors), axis=0)
            centre = centre / (np.linalg.norm(centre) + 1e-9)
            for j, (c, ok) in enumerate(zip(classifications, confident)):
                if not ok and c.class_key == reference and c.embedding is not None:
                    if 1.0 - float(np.dot(c.embedding, centre)) <= tray_consistency_threshold:
                        confident[j] = rescued[j] = True

    sizes = [box_size(d.box) for d in detections]
    size_ok = [size_check(c.class_key, s, size_profiles, size_tolerance) for c, s in zip(classifications, sizes)]
    for j, ok in enumerate(confident):
        if ok and size_ok[j] is False:   # named, but the size does not fit that pill type
            confident[j] = rescued[j] = False

    pills: List[PillResult] = []
    for i, (d, c, ok) in enumerate(zip(detections, classifications, confident), start=1):
        if not ok:
            status, info = PillStatus.UNCERTAIN, {"drug_name": "Uncertain", "active_ingredient": "", "strength": ""}
        else:
            status = PillStatus.MATCH if c.class_key == reference else PillStatus.MISMATCH
            info = describe(c.class_key)
        pills.append(
            PillResult(
                index=i, detection=d, classification=c, status=status,
                display_name=info.get("drug_name") or c.class_key,
                active_ingredient=info.get("active_ingredient", "") or "",
                strength=info.get("strength", "") or "",
                tray_matched=rescued[i - 1],
                manufacturer=info.get("manufacturer", "") or "",
                product_code=info.get("product_code", "") or "",
                size_px=sizes[i - 1],
                size_ok=size_ok[i - 1],
            )
        )

    if not pills:
        tray = TrayStatus.NO_PILLS
    elif any(p.status == PillStatus.MISMATCH for p in pills):
        tray = TrayStatus.MISMATCH
    elif any(p.status == PillStatus.UNCERTAIN for p in pills):
        tray = TrayStatus.UNCERTAIN
    else:
        tray = TrayStatus.MATCH

    return TrayResult(
        status=tray,
        message=MESSAGES[tray],
        pills=pills,
        reference_class=reference,
        expected_class=expected_class,
        note="" if expected_class else NO_EXPECTED_NOTE,
    )
