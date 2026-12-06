#!/usr/bin/env python3
"""Collect every metrics file under reports/ into reports/RESULTS.md (tables for the final report).

Usage:  python scripts/08_summarize_results.py [--note "CPU sandbox run on a 368-image subset"]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def pct(v):
    return "--" if v is None else f"{v:.1%}"


def num(v, d=3):
    return "--" if v is None else f"{v:.{d}f}"


def group_accuracy(pred_csv: Path, own_keys: set):
    """Accuracy of held-out predictions split into ePillID (US) and team-photographed (Canadian) pill types."""
    if not pred_csv.exists() or not own_keys:
        return None
    g = {"US (ePillID)": [0, 0], "Canadian (team photos)": [0, 0]}
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = "Canadian (team photos)" if r["class_key"] in own_keys else "US (ePillID)"
            g[k][0] += 1
            g[k][1] += str(r["correct"]).strip().lower() in ("true", "1")
    return {k: (n, ok / n) for k, (n, ok) in g.items() if n}


def config_value(key: str):
    cfg = ROOT / "configs" / "config.yaml"
    m = re.search(rf"^\s*{key}:\s*([^#\s]+)", cfg.read_text(encoding="utf-8"), re.M) if cfg.exists() else None
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    lines = ["# PillCheck -- results summary", ""]
    if args.note:
        lines += [f"> {args.note}", ""]

    det = load(R / "detector" / "metrics.json")
    if det:
        lines += ["## Detection and counting (YOLOv8s, plan 6.1)", "",
                  "| split | images | mAP@0.5 | mAP@0.5:0.95 | precision | recall | count MAE | exact count | conf |",
                  "|---|---|---|---|---|---|---|---|---|",
                  f"| {det['eval_split']} | {det['n_images_counted']} | {num(det['mAP50'])} | {num(det['mAP50_95'])} | "
                  f"{num(det['precision'])} | {num(det['recall'])} | {num(det['count_mae'], 2)} | "
                  f"{pct(det['exact_count_rate'])} | {det['best_conf_threshold']} |", ""]
    ref = load(R / "detector_author_reference" / "metrics.json")
    if ref:
        lines += [f"Reference only -- dataset author's model `{Path(ref['weights']).name}` on the same split: "
                  f"mAP@0.5 {num(ref['mAP50'])}, count MAE {num(ref['count_mae'], 2)} "
                  "(may have been trained on these images).", ""]

    rows, n_classes = [], {}
    models = [("knn_colour_shape", "Colour + shape k-NN (Assignment 2 method)", R / "classifier"),
              ("scratch_cnn", "CNN from scratch", R / "classifier"),
              ("efficientnet_b0", "EfficientNet-B0 (pretrained), 224 px", R / "classifier"),
              ("efficientnet_b0", "EfficientNet-B0 (pretrained), 320 px", R / "classifier_320px")]
    for arch, label, base in models:
        m = load(base / arch / "metrics.json")
        if m and "test_accuracy" in m:
            n_classes[label] = m.get("num_classes")
            rows.append(f"| {label} | {m.get('num_classes', '--')} | {m['n_test_predictions']} | {pct(m['test_accuracy'])} | "
                        f"{m['test_accuracy_mean_over_rotations']:.1%} +- {m['test_accuracy_std_over_rotations']:.1%} | "
                        f"{num(m['test_macro_f1'])} | {num(m.get('mean_confidence_correct'), 2)} / "
                        f"{num(m.get('mean_confidence_wrong'), 2)} |")
    if rows:
        main_n = n_classes.get("EfficientNet-B0 (pretrained), 224 px")
        lines += [f"## Pill recognition ({main_n or '?'} pill types, 5-fold rotating hold-out, plan 6.2)", "",
                  "| model | pill types | test photos | accuracy | mean +- std over folds | macro F1 | mean conf. right / wrong |",
                  "|---|---|---|---|---|---|---|", *rows, ""]
        older = [k for k, v in n_classes.items() if main_n and v != main_n]
        if older:
            lines += [f"Not comparable: {', '.join(older)} -- trained on a different set of pill types. Re-run "
                      f"04_train_classifier.py for those models to compare them on the same {main_n} types.", ""]
        own_csv = ROOT / "data" / "own_pills" / "own_crops.csv"
        own_keys = set()
        if own_csv.exists():
            with open(own_csv, newline="", encoding="utf-8") as f:
                own_keys = {r["class_key"] for r in csv.DictReader(f)}
        ga = group_accuracy(R / "classifier" / "efficientnet_b0" / "test_predictions.csv", own_keys)
        if ga:
            lines += ["EfficientNet-B0 (224 px) accuracy by group -- overall accuracy is dominated by the many "
                      "team photos; macro F1 weights every pill type equally:", "",
                      "| group | test photos | accuracy |", "|---|---|---|",
                      *[f"| {k} | {n} | {pct(a)} |" for k, (n, a) in ga.items()], ""]

    for arch in ["efficientnet_b0", "scratch_cnn", "knn_colour_shape"]:
        t = load(R / "thresholds" / arch / "summary.json")
        if t and "test" in t:
            tv = t["test"]
            lines += [f"## Confidence-only 'Uncertain' threshold ({arch}, deployed fold-0 model only)", "",
                      f"Chosen on validation photos: **{t['chosen_threshold']}** ({t['rule']}).", "",
                      "| on TEST data | value |", "|---|---|",
                      f"| known pills named (coverage) | {pct(tv['coverage'])} |",
                      f"| accuracy on named pills | {pct(tv['accepted_accuracy'])} |",
                      f"| known pills named wrongly | {int(tv['wrong_and_accepted'])} of {t['n_test_known']} |",
                      f"| unknown pills rejected as Uncertain | {pct(tv.get('unknown_rejection'))} "
                      f"({t['n_test_unknown']} photos of 10 unseen pill types) |", ""]
            break

    nv = load(R / "thresholds" / "efficientnet_b0" / "novelty_summary.json")
    if nv:
        t, b = nv["test"], nv["test_same_conf_without_novelty"]
        # conf_threshold appears under detection AND classification: take the classification one
        cfg_txt = (ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
        m = re.search(r"^classification:.*?^\s*conf_threshold:\s*([^#\s]+)", cfg_txt, re.M | re.S)
        used_conf = m.group(1) if m else None
        lines += ["## Unknown-pill rejection: confidence + novelty (efficientnet_b0)", "",
                  f"Thresholds chosen on validation: confidence >= {nv['conf_threshold']}, novelty <= "
                  f"{nv['novelty_threshold']} ({nv['rule']}).", ""]
        if used_conf and float(used_conf) != float(nv["conf_threshold"]):
            lines += [f"**Used in configs/config.yaml: confidence >= {used_conf}, novelty <= "
                      f"{config_value('novelty_threshold')}.** With the novelty rule on, the confidence limit barely "
                      "matters (validation grid: 0.2 and 0.95 give the same coverage, accuracy and unknown rejection "
                      "within 0.1 point), so 0.95 is kept as a second safety rule. Table below: the script's run.", ""]
        lines += [
                  "| on TEST data | confidence only | + novelty |", "|---|---|---|",
                  f"| unknown pills rejected ({t['n_unknown']} predictions, 10 unseen pill types x 5 fold models) | "
                  f"{pct(b['unknown_rejection'])} | {pct(t['unknown_rejection'])} |",
                  f"| known pills named (coverage) | {pct(b['coverage'])} | {pct(t['coverage'])} |",
                  f"| accuracy on named known pills | {pct(b['accepted_accuracy'])} | {pct(t['accepted_accuracy'])} |", ""]
    st = R / "trays_simulated" / "summary.md"
    if st.exists():
        lines += ["## Simulated trays (tray-level rates, plan 6.3)", "",
                  *[l for l in st.read_text().splitlines()[2:] if "no expected" not in l], ""]
        used = config_value("tray_consistency_threshold")
        if used:
            lines += [f"**Used in configs/config.yaml: {used}** (team choice; the line above is the script's automatic pick).", ""]

    sc = load(R / "size_check" / "summary.json")
    if sc:
        lines += ["## Pill-size check (team pill types only, 05b_size_check.py)", "",
                  f"Size ranges learned per test rotation from the other folds; tolerance {sc['chosen_tolerance']:.2f} "
                  f"(most classifier mistakes caught with <= {sc['max_flag']:.0%} of correct predictions flagged).", "",
                  "| on held-out team photos | value |", "|---|---|",
                  f"| classifier mistakes turned 'Uncertain' | {int(sc['wrong_caught'])} of {int(sc['n_wrong'])} ({pct(sc['wrong_caught_rate'])}) |",
                  f"| confident mistakes caught (conf >= threshold) | {int(sc['confident_wrong_caught'])} of {int(sc['n_confident_wrong'])} |",
                  f"| correct predictions turned 'Uncertain' | {int(sc['correct_flagged'])} of {int(sc['n_correct'])} ({pct(sc['correct_flagged_rate'])}) |",
                  "", f"Enabled in the app: {config_value('size_check') or '--'}. Valid only for photos taken with the "
                  "same camera setup as the training photos; see reports/size_check/caught_by_pair.csv.", ""]

    tr = R / "trays" / "summary.md"
    if tr.exists():
        lines += ["## End-to-end tray evaluation (plan 6.3)", "", *tr.read_text().splitlines()[2:], ""]
    ptr = R / "trays" / "per_tray_results.csv"
    if ptr.exists():
        with open(ptr, newline="", encoding="utf-8") as f:
            pr = list(csv.DictReader(f))
        lines += ["Per tray (pills named = counted - Uncertain - wrongly named):", "",
                  "| photo | scenario | true count | counted | named | wrongly named | Uncertain | tray status |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in pr:
            n, u, w = int(r["pred_count"]), int(r["n_uncertain_pills"]), int(r["n_mismatch_pills"])
            lines.append(f"| {r['image']} | {r['scenario']} | {r['true_count']} | {n} | {n - u - w} | {w} | {u} | {r['status']} |")
        lines += ["", "Every real tray with at least one 'Uncertain' pill is flagged, so the false-alarm rate above "
                  "counts trays the pharmacist must check, not wrong names.", ""]

    pd_csv = R / "photo_diagnostics.csv"
    if pd_csv.exists():
        with open(pd_csv, newline="", encoding="utf-8") as f:
            dr = list(csv.DictReader(f))
        agg = {}
        for r in dr:
            k = (r["colour"], r["crops"])
            a = agg.setdefault(k, [0, 0.0, 0, 0])
            p = int(r["pills"])
            a[0] += p
            a[1] += float(r["best_guess_ok"]) * p
            a[2] += int(r["named_ok"])
            a[3] += int(r["named_wrong"])
        lines += ["## Real-tray test photos (09_photo_diagnostics.py)", "",
                  "7 held-out iPhone photos (one pill type each, yellow ceiling light, never trained on). "
                  "Best guess = top-1 class before the 'Uncertain' rules.", "",
                  "| colour | crops | pills | best guess correct | named correctly | named wrongly |",
                  "|---|---|---|---|---|---|",
                  *[f"| {c} | {cr} | {a[0]} | {pct(a[1] / a[0])} | {a[2]} | {a[3]} |" for (c, cr), a in agg.items()],
                  "", "Per photo (colour as-is, 2000 px crops):", "",
                  "| photo | expected | pills | best guess correct | median conf | median unfamiliarity | named ok / wrong | most common wrong guess |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in dr:
            if r["colour"] == "as-is" and r["crops"] == "2000px":
                lines.append(f"| {r['image']} | {r['expected']} | {r['pills']} | {pct(float(r['best_guess_ok']))} | "
                             f"{float(r['conf']):.2f} | {float(r['unfam']):.2f} | {r['named_ok']} / {r['named_wrong']} | "
                             f"{r['top_wrong_guess'] or '--'} |")
        lines += [""]

    extra = R / "trays" / "notes.md"
    if extra.exists():
        lines += extra.read_text().splitlines() + [""]
    (R / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
