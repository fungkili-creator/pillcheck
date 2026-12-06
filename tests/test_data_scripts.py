import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from synthetic import write_fake_epillid, write_fake_yolo_dataset

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_prepare_epillid_selects_and_splits(tmp_path):
    data = write_fake_epillid(tmp_path / "ePillID_data", classes=("11", "22", "33", "44"), n_cons=5)
    out = tmp_path / "subset"
    run("01_prepare_epillid.py", "--data-root", data, "--num-classes", 3, "--out", out)
    splits = pd.read_csv(out / "splits.csv", dtype={"class_key": str})
    sel = pd.read_csv(out / "selected_classes.csv", dtype={"class_key": str})
    assert len(sel) == 3
    # references only in train; every class has val and test consumer images
    assert set(splits[splits["is_ref"]]["split"]) == {"train"}
    assert (splits[splits["is_ref"]]["fold"] == -1).all()
    per = splits.groupby(["class_key", "split"]).size().unstack(fill_value=0)
    assert (per["val"] >= 1).all() and (per["test"] >= 1).all()
    assert not splits[splits["split"] != "train"]["is_ref"].any()
    # every consumer photo lands in exactly one of the 5 folds, one per fold per class
    cons = splits[~splits["is_ref"]]
    assert (cons.groupby("class_key")["fold"].nunique() == 5).all()
    assert sel["ndc_candidates"].str.match(r"^\d{5}-\d{4};").all()
    unk = pd.read_csv(out / "unknown.csv", dtype={"class_key": str})
    assert set(unk["class_key"]).isdisjoint(set(sel["class_key"]))
    assert (out / "summary.md").exists()


def test_prepare_epillid_explicit_classes(tmp_path):
    data = write_fake_epillid(tmp_path / "d", classes=("11", "22", "33"))
    out = tmp_path / "s"
    run("01_prepare_epillid.py", "--data-root", data, "--classes", "11,33", "--out", out)
    assert set(pd.read_csv(out / "splits.csv", dtype={"class_key": str})["class_key"]) == {"11", "33"}


def test_ndc_from_pilltype_id():
    import importlib.util
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "01_prepare_epillid.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    row = pd.Series({"label_code_id": 51285, "prod_code_id": 92}, name="51285-0092-87_BE305F72")
    assert prep.ndc_candidates(row).split(";")[0] == "51285-0092"


def test_prepare_detection_data_images_train_layout(tmp_path):
    """Kaggle copy on disk: datasets/images/{train,val} + datasets/labels/{train,val}."""
    src = write_fake_yolo_dataset(tmp_path / "k", n_train=10, n_val=4)
    flat = tmp_path / "datasets"
    for split, new in (("train", "train"), ("valid", "val")):
        for kind in ("images", "labels"):
            (flat / kind).mkdir(parents=True, exist_ok=True)
            (src / split / kind).rename(flat / kind / new)
    out = tmp_path / "det"
    run("02_prepare_detection_data.py", "--src", flat, "--out", out, "--test-frac", 0.2)
    stats = json.loads((out / "stats.json").read_text())
    assert stats["train"]["images"] == 8 and stats["test"]["images"] == 2 and stats["val"]["images"] == 4


def test_knn_baseline_cv(tmp_path):
    data = write_fake_epillid(tmp_path / "d", classes=("11", "22", "33"), n_cons=5)
    sub = tmp_path / "s"
    run("01_prepare_epillid.py", "--data-root", data, "--num-classes", 3, "--out", sub, "--unknown-classes", 0)
    rep = tmp_path / "r"
    run("04_train_classifier.py", "--splits", sub / "splits.csv", "--arch", "knn_colour_shape", "--cv",
        "--out", tmp_path / "m", "--reports", rep)
    m = json.loads((rep / "knn_colour_shape" / "metrics.json").read_text())
    assert m["n_test_predictions"] == 15 and len(m["per_rotation"]) == 5
    assert m["test_accuracy"] >= 0.6   # synthetic classes differ clearly in colour


def test_prepare_detection_data(tmp_path):
    src = write_fake_yolo_dataset(tmp_path / "kaggle", n_train=20, n_val=5)
    out = tmp_path / "det"
    run("02_prepare_detection_data.py", "--src", src, "--out", out, "--test-frac", 0.1)
    stats = json.loads((out / "stats.json").read_text())
    assert stats["train"]["images"] == 18 and stats["test"]["images"] == 2 and stats["val"]["images"] == 5
    assert "test: test.txt" in (out / "data.yaml").read_text()


def test_lookup_offline_template(tmp_path):
    sel = tmp_path / "selected.csv"
    pd.DataFrame({"class_key": ["11"], "ndc_candidates": ["00093-058;00093-0058"]}).to_csv(sel, index=False)
    out = tmp_path / "lookup.csv"
    run("06_build_lookup.py", "--selected", sel, "--out", out, "--offline")
    df = pd.read_csv(out, dtype=str)
    assert df.loc[0, "class_key"] == "11" and df.loc[0, "ndc"] == "00093-058"
    assert "verified_by" in df.columns


def test_evaluate_trays_demo(tmp_path):
    from synthetic import make_tray
    import cv2

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    rows = []
    for i, (cols, mism, exp) in enumerate([
        (["yellow"] * 6, 0, "demo_yellow"),
        (["yellow"] * 5 + ["blue"], 1, "demo_yellow"),
        (["white"] * 7, 0, ""),
        (["white"] * 4 + ["red"], 1, ""),
    ]):
        img, _ = make_tray(cols, seed=10 + i)
        cv2.imwrite(str(imgs / f"t{i}.jpg"), img)
        rows.append({"image": f"t{i}.jpg", "expected_class": exp, "true_count": len(cols), "has_mismatch": mism,
                     "scenario": "known", "notes": ""})
    ann = tmp_path / "ann.csv"
    pd.DataFrame(rows).to_csv(ann, index=False)
    rep = tmp_path / "rep"
    run("07_evaluate_trays.py", "--demo", "--annotations", ann, "--images", imgs, "--reports", rep)
    s = json.loads((rep / "summary.json").read_text())
    assert s["count_mae"] == 0.0
    assert s["mismatch_detection_rate"] == 1.0
    assert s["false_alarm_rate"] == 0.0
    assert (rep / "summary.md").exists()


torch = pytest.importorskip("torch")


def test_train_classifier_smoke(tmp_path):
    data = write_fake_epillid(tmp_path / "d", classes=("11", "22", "33"), n_cons=5)
    sub = tmp_path / "s"
    run("01_prepare_epillid.py", "--data-root", data, "--num-classes", 2, "--out", sub)
    models, reports = tmp_path / "m", tmp_path / "r"
    run("04_train_classifier.py", "--splits", sub / "splits.csv", "--arch", "scratch_cnn", "--epochs", 2,
        "--batch", 8, "--img-size", 64, "--repeat-train", 2, "--workers", 0, "--out", models, "--reports", reports)
    m = json.loads((reports / "scratch_cnn" / "metrics.json").read_text())
    assert m["num_classes"] == 2 and "test_accuracy" in m and m["per_rotation"][0]["temperature"] > 0
    assert (reports / "scratch_cnn" / "confusion_matrix.png").exists()

    from pillcheck.classifier import PillClassifier
    import cv2

    clf = PillClassifier(str(models / "scratch_cnn_best.pt"), device="cpu")
    img = cv2.imread(str(next((data / "classification_data").rglob("*.jpg"))))
    out = clf.classify([img, img])
    assert len(out) == 2 and out[0].class_key in {"11", "22", "33"} and 0 <= out[0].confidence <= 1

    run("05_tune_thresholds.py", "--arch", "scratch_cnn", "--pred-dir", reports / "scratch_cnn",
        "--checkpoint", models / "scratch_cnn_best.pt", "--unknown-csv", sub / "unknown.csv",
        "--reports", tmp_path / "thr")
    s = json.loads((tmp_path / "thr" / "summary.json").read_text())
    assert 0.2 <= s["chosen_threshold"] <= 0.99 and "test" in s
