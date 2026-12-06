import numpy as np
import pytest

from pillcheck.classifier import DemoClassifier, letterbox_square
from pillcheck.config import load_config
from pillcheck.detector import ContourPillDetector, sort_reading_order
from pillcheck.lookup import DrugLookup
from pillcheck.pipeline import PillCheckPipeline, build_pipeline, crop_boxes
from pillcheck.results import Classification, Detection, TrayStatus
from synthetic import make_tray


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image, conf=None):
        return [Detection(tuple(b), 0.9) for b in self.boxes]


class StubClassifier:
    class_keys = ["A", "B"]

    def __init__(self, keys, confs):
        self.keys, self.confs = keys, confs

    def classify(self, crops):
        assert len(crops) == len(self.keys)
        return [Classification(k, c, c, [(k, c)]) for k, c in zip(self.keys, self.confs)]


def test_crop_boxes_clamps_and_pads():
    img = np.zeros((100, 100, 3), np.uint8)
    crops = crop_boxes(img, [Detection((-5, -5, 20, 20), 1.0), Detection((90, 90, 100, 100), 1.0)], pad=0.1)
    assert crops[0].shape[:2] == (22, 22)
    assert crops[1].shape[0] > 0 and crops[1].shape[1] > 0


def test_letterbox_keeps_aspect():
    out = letterbox_square(np.full((50, 100, 3), 255, np.uint8), 64)
    assert out.shape == (64, 64, 3)
    assert out[0, 32].sum() == 0 and out[32, 32].sum() > 0


def test_pipeline_with_stubs_flags_mismatch():
    img, boxes = make_tray(["white", "white", "blue"], seed=1)
    lookup = DrugLookup(__import__("pandas").DataFrame([{"class_key": "A", "drug_name": "Drug A"}]))
    pipe = PillCheckPipeline(StubDetector(boxes), StubClassifier(["A", "A", "B"], [0.9, 0.9, 0.9]), lookup)
    out = pipe.run(img, expected_class="A")
    assert out.result.status == TrayStatus.MISMATCH
    assert out.result.count == 3
    assert out.annotated_bgr.shape == img.shape
    assert out.result.counts_by_name() == {"Drug A": 2, "B": 1}


@pytest.mark.parametrize("n,seed", [(5, 0), (12, 1), (20, 2)])
def test_demo_detector_counts_separated_pills(n, seed):
    colours = ["white", "yellow", "pink", "blue", "red", "orange", "green"]
    img, _ = make_tray([colours[i % len(colours)] for i in range(n)], size=(800, 1000), seed=seed, radius=26)
    assert len(ContourPillDetector().detect(img)) == n


def test_demo_end_to_end_same_colour_tray_matches():
    cfg = load_config()
    pipe, is_demo = build_pipeline(cfg, demo=True)
    assert is_demo
    img, _ = make_tray(["yellow"] * 8, seed=3)
    out = pipe.run(img, expected_class="demo_yellow")
    assert out.result.count == 8
    assert out.result.status == TrayStatus.MATCH, [(p.classification.class_key, p.classification.confidence)
                                                   for p in out.result.pills]


def test_demo_end_to_end_odd_pill_out():
    pipe, _ = build_pipeline(load_config(), demo=True)
    img, _ = make_tray(["yellow"] * 7 + ["blue"], seed=4)
    out = pipe.run(img)
    assert out.result.status == TrayStatus.MISMATCH
    assert out.result.reference_class == "demo_yellow"


def test_reading_order():
    dets = [Detection((100, 0, 120, 20), 1), Detection((0, 0, 20, 20), 1), Detection((0, 100, 20, 120), 1)]
    ordered = sort_reading_order(dets)
    assert [d.box[:2] for d in ordered] == [(0, 0), (100, 0), (0, 100)]


def test_demo_classifier_lookup_is_marked_demo():
    t = DemoClassifier.lookup_table()
    assert all(t["drug_name"].str.startswith("DEMO"))
