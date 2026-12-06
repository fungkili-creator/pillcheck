#!/usr/bin/env python3
"""Pill-size check: learn each team pill type's size range and measure whether it catches
classifier mistakes (e.g. olmesartan 20 mg vs allopurinol 100 mg, two white round tablets).

Why: the classifier sees every pill rescaled to the same square, so it cannot use physical size.
With photos taken at the same camera height, the size of the detector box (in pixels, photo scaled
to 2000 px like the app) is a real feature.

Inputs
  data/epillid_subset/splits.csv                    team crops with their fold (from 01_prepare_epillid.py)
  data/own_pills/own_crops.csv                      which pill types are team-photographed (01a)
  reports/classifier/<arch>/test_predictions.csv    classifier predictions on held-out photos (04 --cv)

Fair test: for test rotation r, the size ranges are learned only from team crops NOT in fold r,
then applied to that rotation's test predictions. Only team pill types are checked (ePillID photos
have no physical scale).

For each tolerance t, a prediction is flagged when the measured size is outside
[lo * (1 - t), hi * (1 + t)] of the PREDICTED pill type (lo/hi = 2nd/98th percentile in training).
  wrong_caught     classifier mistakes that the size check flags  (good)
  correct_flagged  correct predictions that the size check flags  (cost: more "Uncertain")
Choice: the tolerance that catches the most mistakes while flagging at most --max-flag of correct
predictions (ties -> larger tolerance, i.e. the safer margin for camera-height variation).

Outputs
  models/classifier/size_profiles.json              size ranges from ALL team crops + chosen tolerance (app)
  reports/size_check/tolerance_sweep.csv, summary.json, caught_by_pair.csv
  --write-config                                    sets classification.size_check: true and size_tolerance

Usage
-----
python scripts/05b_size_check.py --arch efficientnet_b0 --write-config
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pillcheck.config import load_config  # noqa: E402
from pillcheck.sizecheck import build_profiles, save_profiles, size_fits, size_from_crop_shape  # noqa: E402

TOLERANCES = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]


def image_hw(path: str):
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        return h, w
    except Exception:
        import cv2

        im = cv2.imread(path)
        return (None, None) if im is None else im.shape[:2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--splits", default=str(ROOT / "data" / "epillid_subset" / "splits.csv"))
    ap.add_argument("--own-manifest", default=str(ROOT / "data" / "own_pills" / "own_crops.csv"))
    ap.add_argument("--max-flag", type=float, default=0.02,
                    help="largest acceptable share of CORRECT predictions turned 'Uncertain' by the size check")
    ap.add_argument("--q-lo", type=float, default=0.02)
    ap.add_argument("--q-hi", type=float, default=0.98)
    ap.add_argument("--config", default=None)
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pad = float(cfg["classification"].get("crop_padding", 0.1))
    conf_thr = float(cfg["classification"]["conf_threshold"])

    own_keys = set(pd.read_csv(args.own_manifest, dtype=str)["class_key"])
    sp = pd.read_csv(args.splits, dtype={"class_key": str})
    sp["is_ref"] = sp["is_ref"].astype(str).str.lower().isin(["true", "1"])
    team = sp[sp["class_key"].isin(own_keys) & ~sp["is_ref"]].copy()   # close-ups have another scale
    if team.empty:
        sys.exit("No team crops in splits.csv -- run 01a_crop_own_pills.py and 01_prepare_epillid.py --own-manifest.")
    hw = team["image_path"].map(image_hw)
    team["size"] = [size_from_crop_shape(h, w, pad) if h else np.nan for h, w in hw]
    team = team.dropna(subset=["size"])
    print(f"{len(team)} team crops of {team['class_key'].nunique()} pill types measured (crop padding {pad})")

    pred_path = ROOT / "reports" / "classifier" / args.arch / "test_predictions.csv"
    pr = pd.read_csv(pred_path, dtype={"class_key": str, "pred": str})
    pr["correct"] = pr["correct"].astype(str).str.lower().isin(["true", "1"])
    size_of = dict(zip(team["image_path"], team["size"]))
    ev = pr[pr["class_key"].isin(own_keys) & pr["image_path"].isin(size_of)].copy()
    ev["size"] = ev["image_path"].map(size_of)
    fold_of = dict(zip(team["image_path"], team["fold"]))
    print(f"{len(ev)} held-out predictions on team photos ({(~ev['correct']).sum()} classifier mistakes)")

    # per-rotation profiles learned without the test fold
    prof_by_rot = {}
    for r in sorted(ev["rotation"].unique()):
        tr = team[team["fold"] != r]
        prof_by_rot[r] = build_profiles(tr.groupby("class_key")["size"].apply(list).to_dict(), args.q_lo, args.q_hi)
    assert all(fold_of[p] == r for p, r in zip(ev["image_path"], ev["rotation"])), "rotation != test fold"

    def flags(tol):
        out = []
        for _, row in ev.iterrows():
            prof = prof_by_rot[row["rotation"]].get(row["pred"])
            out.append(prof is not None and not size_fits(row["size"], prof, tol))
        return np.array(out)

    rows, flag_at = [], {}
    wrong, conf = ~ev["correct"].to_numpy(), (ev["confidence"] >= conf_thr).to_numpy()
    for t in TOLERANCES:
        f = flags(t)
        flag_at[t] = f
        rows.append({
            "tolerance": t,
            "wrong_caught": int((f & wrong).sum()), "n_wrong": int(wrong.sum()),
            "wrong_caught_rate": float((f & wrong).sum() / max(wrong.sum(), 1)),
            "confident_wrong_caught": int((f & wrong & conf).sum()), "n_confident_wrong": int((wrong & conf).sum()),
            "correct_flagged": int((f & ~wrong).sum()), "n_correct": int((~wrong).sum()),
            "correct_flagged_rate": float((f & ~wrong).sum() / max((~wrong).sum(), 1)),
        })
    sweep = pd.DataFrame(rows)
    ok = sweep[sweep["correct_flagged_rate"] <= args.max_flag]
    if ok.empty:
        chosen = float(sweep["tolerance"].max())
        print(f"No tolerance flags <= {args.max_flag:.0%} of correct predictions; using the largest ({chosen}).")
    else:
        best = ok["wrong_caught"].max()
        chosen = float(ok[ok["wrong_caught"] == best]["tolerance"].max())

    pd.set_option("display.width", 160)
    print("\n" + sweep.round(3).to_string(index=False))
    s = sweep.set_index("tolerance").loc[chosen]
    print(f"\nChosen tolerance: {chosen:.2f}  (most mistakes caught with <= {args.max_flag:.0%} of correct "
          f"predictions flagged)")
    print(f"  classifier mistakes caught: {int(s.wrong_caught)} of {int(s.n_wrong)} "
          f"({s.wrong_caught_rate:.0%}); of the CONFIDENT mistakes (conf >= {conf_thr}): "
          f"{int(s.confident_wrong_caught)} of {int(s.n_confident_wrong)}")
    print(f"  correct predictions turned 'Uncertain': {int(s.correct_flagged)} of {int(s.n_correct)} "
          f"({s.correct_flagged_rate:.1%})")

    f = flag_at[chosen]
    pairs = (ev[wrong].assign(caught=f[wrong]).groupby(["class_key", "pred"])["caught"]
             .agg(mistakes="size", caught="sum").reset_index().sort_values("mistakes", ascending=False))
    print("\nMistakes by pair (true -> predicted) and how many the size check catches:")
    print(pairs.to_string(index=False))

    # deployment profiles: all team crops
    profiles = build_profiles(team.groupby("class_key")["size"].apply(list).to_dict(), args.q_lo, args.q_hi)
    print("\nSize ranges for the app (px, longer side of the detector box, photo scaled to "
          f"{cfg.get('app', {}).get('max_image_side', 2000)} px):")
    for k, p in sorted(profiles.items()):
        print(f"  {k:14s} {p['lo']:6.0f} - {p['hi']:6.0f}  (median {p['median']:.0f}, n={p['n']})")
    out_json = Path(cfg["paths"].get("size_profiles", ROOT / "models" / "classifier" / "size_profiles.json"))
    save_profiles(out_json, profiles, chosen, {
        "created": str(date.today()), "crop_padding": pad, "quantiles": [args.q_lo, args.q_hi],
        "max_image_side": cfg.get("app", {}).get("max_image_side", 2000),
        "note": "Valid only for photos taken at the same camera height/resolution as the team training photos.",
    })
    rep = ROOT / "reports" / "size_check"
    rep.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(rep / "tolerance_sweep.csv", index=False)
    pairs.to_csv(rep / "caught_by_pair.csv", index=False)
    (rep / "summary.json").write_text(json.dumps({"chosen_tolerance": chosen, "max_flag": args.max_flag,
                                                  **{k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                                                     for k, v in s.items()}}, indent=2))
    print(f"\nWrote {out_json} and {rep}")

    if args.write_config:
        cfgp = Path(args.config) if args.config else ROOT / "configs" / "config.yaml"
        text = cfgp.read_text(encoding="utf-8")
        text, n1 = re.subn(r"(size_check:\s*)(true|false)", r"\g<1>true", text, count=1)
        text, n2 = re.subn(r"(size_tolerance:\s*)[0-9.]+", rf"\g<1>{chosen:.2f}", text, count=1)
        if n1 and n2:
            cfgp.write_text(text, encoding="utf-8")
            print(f"Updated {cfgp}: size_check true, size_tolerance {chosen:.2f}")
        else:
            print(f"Could not find size_check / size_tolerance in {cfgp}; set them by hand.")


if __name__ == "__main__":
    main()
