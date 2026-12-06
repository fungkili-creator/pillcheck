#!/usr/bin/env python3
"""Weeks 3-4 -- tray-level verification on SIMULATED trays built from held-out crops.

Why: the plan's targets (mismatch detection >= 90%, false-alarm rate) are tray-level, and a
per-pill "Uncertain" rate compounds over a tray (if 10% of pills are uncertain, a 20-pill matching
tray is almost always flagged). Before the team's own tray photos exist, this script measures the
tray-level effect of the verification settings using pills the models never saw.

How a simulated tray is built (per fold model r, so every crop is unseen by the model scoring it):
  * expected drug A: n pills (8-20) = augmented copies of A's held-out consumer photo(s) of fold r
    (random rotation, scale, small brightness/blur change) -> same drug, same lighting, like a real tray
  * "matching"          : all n pills are A
  * "mismatch_known"    : 1-2 pills replaced by another selected drug B (its fold-r photo)
  * "mismatch_unknown"  : 1-2 pills replaced by a photo of a pill type never trained on (unknown.csv test)
Detection is skipped (crops are given), so this isolates classification + verification.

Settings compared:  softmax only  |  + novelty  |  + novelty + same-tray consistency
Usage
-----
python scripts/07b_simulated_tray_eval.py --arch efficientnet_b0 [--write-config]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillcheck.classifier import PillClassifier, build_prototypes  # noqa: E402
from pillcheck.config import load_config  # noqa: E402
from pillcheck.metrics import false_alarm_rate, mismatch_detection_rate  # noqa: E402
from pillcheck.results import Detection  # noqa: E402
from pillcheck.verify import verify_tray  # noqa: E402


def augment(img, rng):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(0.85, 1.15))
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.convertScaleAbs(out, alpha=rng.uniform(0.9, 1.1), beta=rng.uniform(-10, 10))
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--splits", default=str(ROOT / "data" / "epillid_subset" / "splits.csv"))
    ap.add_argument("--unknown-csv", default=str(ROOT / "data" / "epillid_subset" / "unknown.csv"))
    ap.add_argument("--trays-per-class", type=int, default=3, help="per tray type, per class, per fold")
    ap.add_argument("--consistency", type=float, nargs="*", default=[0.05, 0.1, 0.15, 0.2, 0.25])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-config", action="store_true", help="store the best consistency threshold")
    ap.add_argument("--reports", default=str(ROOT / "reports" / "trays_simulated"))
    args = ap.parse_args()

    cfg = load_config()
    c = cfg["classification"]
    conf_t, nov_t = float(c["conf_threshold"]), c.get("novelty_threshold")
    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.splits, dtype={"class_key": str})
    k = int(df["fold"].max()) + 1
    unk = pd.read_csv(args.unknown_csv, dtype={"class_key": str})
    unk_imgs = [cv2.imread(p) for p in unk.loc[unk["split"] == "test", "image_path"]]
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)

    trays = []  # (rotation, tray_type, expected, list[Classification])
    for r in range(k):
        ck = ROOT / "models" / "classifier" / f"{args.arch}_fold{r}.pt"
        if not ck.exists():
            continue
        clf = PillClassifier(str(ck), device="cpu")
        val_fold = (r + 1) % k
        train = df[(df["fold"] != r) & (df["fold"] != val_fold)]
        clf.prototypes = build_prototypes(clf, train.groupby("class_key")["image_path"].apply(list).to_dict())
        held = df[df["fold"] == r].groupby("class_key")["image_path"].apply(list).to_dict()
        keys = sorted(held)
        for a in keys:
            src_a = [cv2.imread(p) for p in held[a]]
            for kind in ("matching", "mismatch_known", "mismatch_unknown"):
                for _ in range(args.trays_per_class):
                    n = int(rng.integers(8, 21))
                    crops = [augment(src_a[int(rng.integers(len(src_a)))], rng) for _ in range(n)]
                    if kind != "matching":
                        m = int(rng.integers(1, 3))
                        if kind == "mismatch_known":
                            b = keys[(keys.index(a) + int(rng.integers(1, len(keys)))) % len(keys)]
                            pool = [cv2.imread(p) for p in held[b]]
                        else:
                            pool = [unk_imgs[int(rng.integers(len(unk_imgs)))]]
                        for j in rng.choice(n, m, replace=False):
                            crops[j] = augment(pool[int(rng.integers(len(pool)))], rng)
                    trays.append((r, kind, a, clf.classify(crops)))
        print(f"fold {r}: {len(trays)} trays so far", flush=True)

    settings = {"softmax only": dict(novelty_threshold=None, tray_consistency_threshold=None),
                "+ novelty": dict(novelty_threshold=nov_t, tray_consistency_threshold=None)}
    for t in args.consistency:
        settings[f"+ novelty + tray consistency {t}"] = dict(novelty_threshold=nov_t, tray_consistency_threshold=t)

    rows = []
    for name, kw in settings.items():
        for expected_mode in ("expected selected", "no expected"):
            res = []
            for r, kind, a, cls in trays:
                tr = verify_tray([Detection((0, 0, 1, 1), 1.0)] * len(cls), cls,
                                 expected_class=a if expected_mode == "expected selected" else None,
                                 conf_threshold=conf_t, **kw)
                res.append({"kind": kind, "flagged": tr.flagged, "status": tr.status.value})
            d = pd.DataFrame(res)
            hm = d["kind"] != "matching"
            rows.append({
                "setting": name, "mode": expected_mode,
                "mismatch_detection_rate": mismatch_detection_rate(hm, d["flagged"]),
                "detect_known_mismatch": float(d.loc[d["kind"] == "mismatch_known", "flagged"].mean()),
                "detect_unknown_mismatch": float(d.loc[d["kind"] == "mismatch_unknown", "flagged"].mean()),
                "false_alarm_rate": false_alarm_rate(hm, d["flagged"]),
                "matching_trays_all_match": float((d.loc[~hm, "status"] == "match").mean()),
                "n_trays": len(d),
            })
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)

    sel = table[(table["mode"] == "expected selected") & table["setting"].str.contains("consistency")]
    ok = sel[sel["mismatch_detection_rate"] >= 0.9]
    best = (ok if len(ok) else sel).sort_values(["false_alarm_rate", "mismatch_detection_rate"],
                                                ascending=[True, False]).iloc[0]
    best_t = float(best["setting"].rsplit(" ", 1)[1])
    note = (f"conf_threshold {conf_t}, novelty_threshold {nov_t}; {len(trays)} simulated trays "
            f"({args.trays_per_class} per class x tray type x fold), 8-20 pills each.")
    md = ["# Simulated tray evaluation", "", note, "",
          "| setting | mode | mismatch detection | known-drug mismatch | unknown-pill mismatch | false alarms |",
          "|---|---|---|---|---|---|"]
    for _, x in table.iterrows():
        md.append(f"| {x['setting']} | {x['mode']} | {x['mismatch_detection_rate']:.1%} | "
                  f"{x['detect_known_mismatch']:.1%} | {x['detect_unknown_mismatch']:.1%} | {x['false_alarm_rate']:.1%} |")
    md += ["", f"Selected tray-consistency threshold: **{best_t}** (lowest false-alarm rate with mismatch detection >= 90%)."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps({"note": note, "best_consistency": best_t,
                                                 "table": rows}, indent=2))
    print("\n".join(md))

    if args.write_config:
        p = ROOT / "configs" / "config.yaml"
        s = re.sub(r"(tray_consistency_threshold:\s*)(null|[0-9.]+)", rf"\g<1>{best_t:.2f}", p.read_text(), count=1)
        p.write_text(s)
        print(f"Updated tray_consistency_threshold = {best_t} in {p}")


if __name__ == "__main__":
    main()
