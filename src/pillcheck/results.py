"""Plain data containers shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class TrayStatus(str, Enum):
    MATCH = "match"
    MISMATCH = "mismatch"
    UNCERTAIN = "uncertain"
    NO_PILLS = "no_pills"


class PillStatus(str, Enum):
    MATCH = "match"
    MISMATCH = "mismatch"
    UNCERTAIN = "uncertain"


@dataclass
class Detection:
    """One detected pill. Box is (x1, y1, x2, y2) in pixel coordinates of the input image."""
    box: Tuple[float, float, float, float]
    det_conf: float


@dataclass
class Classification:
    """Classifier output for one crop."""
    class_key: str                      # model class (ePillID pilltype_id)
    confidence: float                   # top-1 probability (after temperature scaling)
    margin: float                       # top-1 minus top-2 probability
    top_k: List[Tuple[str, float]] = field(default_factory=list)
    novelty: float = 0.0                # 1 - cosine similarity to the nearest class prototype (0 = typical)
    embedding: Optional[object] = field(default=None, repr=False)  # L2-normalised feature vector (numpy)


@dataclass
class PillResult:
    index: int                          # 1-based number drawn on the image
    detection: Detection
    classification: Classification
    status: PillStatus = PillStatus.UNCERTAIN
    display_name: str = "Uncertain"     # drug name shown to the user ("Uncertain" when low confidence)
    active_ingredient: str = ""
    strength: str = ""
    tray_matched: bool = False          # named via the same-tray consistency rule, not on its own
    manufacturer: str = ""              # company whose product this is (appearance differs by manufacturer)
    product_code: str = ""              # "DIN 02378620" (Canada) or "NDC 00093-1049" (US)
    size_px: float = 0.0                # longer side of the detector box (px, photo scaled to max_image_side)
    size_ok: Optional[bool] = None      # size check: True fits, False does not fit the named pill, None not checked


@dataclass
class TrayResult:
    status: TrayStatus
    message: str
    pills: List[PillResult]
    reference_class: Optional[str]      # expected class, or majority class when none was selected
    expected_class: Optional[str]
    note: str = ""

    @property
    def count(self) -> int:
        return len(self.pills)

    @property
    def flagged(self) -> bool:
        """Plan Section 6.3: a tray is 'flagged' when the result is Mismatch or Uncertain."""
        return self.status in (TrayStatus.MISMATCH, TrayStatus.UNCERTAIN)

    def counts_by_name(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for p in self.pills:
            counts[p.display_name] = counts.get(p.display_name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
