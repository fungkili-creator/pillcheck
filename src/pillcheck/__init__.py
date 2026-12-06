"""PillCheck: automated pill counting and same-drug verification.

Pipeline (plan Section 5):
    1. Detect & count   -> YOLOv8 bounding boxes        (pillcheck.detector)
    2. Crop             -> one image per pill            (pillcheck.pipeline.crop_boxes)
    3. Classify         -> EfficientNet-B0 / scratch CNN (pillcheck.classifier)
    4. Verify & report  -> rule-based match/mismatch/uncertain + DailyMed lookup
                           (pillcheck.verify, pillcheck.lookup)
"""

__version__ = "0.1.0"

from .results import Detection, PillResult, TrayResult, TrayStatus  # noqa: F401
from .verify import verify_tray, MESSAGES  # noqa: F401
