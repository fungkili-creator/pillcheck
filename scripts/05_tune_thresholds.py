#!/usr/bin/env python3
"""Week 3 -- choose the classification confidence threshold for "Uncertain", and measure how
well it rejects pills the model was never trained on.

Inputs
  reports/classifier/<arch>/val_predictions.csv   known pills, validation photos (from 04 --cv)
  reports/classifier/<arch>/test_predictions.csv  known pills, held-out test photos
  data/epillid_subset/unknown.csv                 photos of NON-selected pill types; split "val"
                                                  types are used for tuning, "test" types only
                                                  for the final report (different pill types)

For each threshold t:
  coverage            share of known pills the system names (confidence >= t)
  accepted_accuracy   accuracy on the pills it names
  unknown_rejection   share of unknown pills labelled "Uncertain" (confidence < t)

Choice (validation only): the threshold with the best balanced score
  0.5 * accepted_accuracy_gain + 0.5 * unknown_rejection
subject to coverage >= --min-coverage, or -- without unknown photos -- the lowest threshold whose
accepted accuracy reaches --target-accuracy. The chosen value is then reported on the test data.

Plan Section 4.3: we do not assume the threshold rejects unknown pills; this script measures it.

Usage
-----
python scripts/05_tune_thresholds.py --arch efficientnet_b0 --write-config
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillcheck.metrics import selective_accuracy  # noqa: E402

THRESHOLDS = [round(x, 2) for x in np.arange(0.20, 0.991, 0.05)]


def load_model(arch: str, ckpt: Path):
    if arch == "knn_colour_shape":
        from pillcheck.classical import ColourShapeKNN

        return ColourShapeKNN.load(ckpt)
    from pillcheck.classifier import PillClassifier

    return PillClassifier(str(ckpt))


def confidences(model, paths) -> np.ndarray:
    import cv2

    crops = [cv2.imread(p) for p in paths]
    return np.array([c.confidence for c in model.classify([c for c in crops if c is not None])])


def sweep(known: pd.DataFrame, unk_conf) -> pd.DataFrame:
    rows = []
    base = float(known["correct"].mean())
    for t in THRESHOLDS:
        r = selective_accuracy(known["class_key"], known["pred"], known["confidence"], t)
        r["accuracy_gain"] = (r["accepted_accuracy"] - base) / max(1e-9, 1 - base) if r["coverage"] > 0 else 0.0
        if unk_conf is not None and len(unk_conf):
            r["unknown_rejection"] = float((unk_conf < t).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--checkpoint", help="default: models/classifier/<arch>_best.pt (.pkl for k-NN)")
    ap.add_argument("--pred-dir", help="default: reports/classifier/<arch>")
    ap.add_argument("--unknown-csv", default=str(ROOT / "data" / "epillid_subset" / "unknown.csv"))
    ap.add_argument("--target-accuracy", type=float, default=0.95, help="used when no unknown photos exist")
    ap.add_argument("--min-coverage", type=float, default=0.6)
    ap.add_argument("--novelty", action="store_true",
                    help="also tune the embedding-distance (novelty) rule; CNN models only. Stores class "
                         "prototypes in the deployed checkpoint.")
    ap.add_argument("--splits", default=str(ROOT / "data" / "epillid_subset" / "splits.csv"))
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--reports", default=None, help="default: reports/thresholds/<arch>")
    args = ap.parse_args()

    rep = Path(args.pred_dir or ROOT / "reports" / "classifier" / args.arch)
    ext = ".pkl" if args.arch == "knn_colour_shape" else ".pt"
    ckpt = Path(args.checkpoint or ROOT / "models" / "classifier" / f"{args.arch}_best{ext}")
    out = Path(args.reports or ROOT / "reports" / "thresholds" / args.arch)
    out.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(rep / "val_predictions.csv", dtype={"class_key": str, "pred": str})
    test = pd.read_csv(rep / "test_predictions.csv", dtype={"class_key": str, "pred": str}) \
        if (rep / "test_predictions.csv").exists() else None
    unk_val = unk_test = None
    if Path(args.unknown_csv).exists():
        u = pd.read_csv(args.unknown_csv, dtype={"class_key": str})
        model = load_model(args.arch, ckpt)
        unk_val = confidences(model, u.loc[u["split"] == "val", "image_path"].tolist())
        unk_test = confidences(model, u.loc[u["split"] == "test", "image_path"].tolist())

    tv = sweep(val, unk_val)
    ok = tv[tv["coverage"] >= args.min_coverage]
    if "unknown_rejection" in tv and len(ok):
        score = 0.5 * ok["accuracy_gain"] + 0.5 * ok["unknown_rejection"]
        chosen = float(ok.loc[score.idxmax(), "threshold"])
        rule = f"max 0.5*accuracy_gain + 0.5*unknown_rejection with coverage >= {args.min_coverage}"
    else:
        hit = tv[tv["accepted_accuracy"] >= args.target_accuracy]
        chosen = float(hit["threshold"].min()) if len(hit) else float(tv.loc[tv["accepted_accuracy"].idxmax(), "threshold"])
        rule = f"lowest threshold with accepted accuracy >= {args.target_accuracy}"
    tv.to_csv(out / "threshold_sweep_val.csv", index=False)

    summary = {"arch": args.arch, "chosen_threshold": chosen, "rule": rule,
               "validation": tv[tv["threshold"] == chosen].iloc[0].to_dict(),
               "n_val_known": int(len(val)), "n_val_unknown": int(0 if unk_val is None else len(unk_val))}
    if test is not None:
        tt = sweep(test, unk_test)
        tt.to_csv(out / "threshold_sweep_test.csv", index=False)
        summary["test"] = tt[tt["threshold"] == chosen].iloc[0].to_dict()
        summary["n_test_known"] = int(len(test))
        summary["n_test_unknown"] = int(0 if unk_test is None else len(unk_test))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2 if test is not None else 1, figsize=(12 if test is not None else 6.5, 4),
                                 squeeze=False)
        for ax, (name, t) in zip(axes[0], [("validation", tv)] + ([("test", tt)] if test is not None else [])):
            ax.plot(t["threshold"], t["accepted_accuracy"], marker="o", label="accuracy on named pills")
            ax.plot(t["threshold"], t["coverage"], marker="s", label="known pills named (coverage)")
            if "unknown_rejection" in t:
                ax.plot(t["threshold"], t["unknown_rejection"], marker="^", label="unknown pills -> Uncertain")
            ax.axvline(chosen, ls="--", c="grey", lw=1)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("classification confidence threshold")
            ax.set_title(f"{args.arch} -- {name}")
            ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "threshold_sweep.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)

    print(tv.round(3).to_string(index=False))
    print(f"\nChosen threshold: {chosen}  ({rule})")
    if "test" in summary:
        print("At this threshold on TEST:", {k: round(v, 3) if isinstance(v, float) else v
                                            for k, v in summary["test"].items()})

    nov_thr = None
    if args.novelty and args.arch != "knn_colour_shape" and Path(args.unknown_csv).exists():
        chosen, nov_thr = novelty_analysis(args, ckpt, out)

    if args.write_config:
        cfg = ROOT / "configs" / "config.yaml"
        text = cfg.read_text()
        text = re.sub(r"(classification:\s*\n\s*conf_threshold:\s*)[0-9.]+", rf"\g<1>{chosen:.2f}", text, count=1)
        text = re.sub(r"(novelty_threshold:\s*)(null|[0-9.]+)", rf"\g<1>{'null' if nov_thr is None else f'{nov_thr:.2f}'}",
                      text, count=1)
        cfg.write_text(text)
        print(f"Updated classification thresholds in {cfg}: conf {chosen:.2f}, novelty {nov_thr}")


def novelty_analysis(args, deployed_ckpt: Path, out: Path):
    """Joint (confidence, novelty) rule. Each fold model gets prototypes from ITS OWN training images
    and is scored on its own val/test photos; unknown photos are scored by every fold model."""
    import cv2
    import torch

    from pillcheck.classifier import PillClassifier, build_prototypes

    df = pd.read_csv(args.splits, dtype={"class_key": str})
    k = int(df["fold"].max()) + 1
    u = pd.read_csv(args.unknown_csv, dtype={"class_key": str})
    unk_imgs = {s: [cv2.imread(p) for p in u.loc[u["split"] == s, "image_path"]] for s in ("val", "test")}
    rows = []
    for r in range(k):
        ck = ROOT / "models" / "classifier" / f"{args.arch}_fold{r}.pt"
        if not ck.exists():
            continue
        clf = PillClassifier(str(ck), device="cpu")
        val_fold = (r + 1) % k
        train = df[(df["fold"] != r) & (df["fold"] != val_fold)]
        clf.prototypes = build_prototypes(clf, train.groupby("class_key")["image_path"].apply(list).to_dict())
        for split, fold_id in (("val", val_fold), ("test", r)):
            part = df[df["fold"] == fold_id]
            res = clf.classify([cv2.imread(p) for p in part["image_path"]])
            rows += [{"rotation": r, "split": split, "known": True, "correct": c.class_key == t,
                      "confidence": c.confidence, "novelty": c.novelty} for c, t in zip(res, part["class_key"])]
            res = clf.classify(unk_imgs[split])
            rows += [{"rotation": r, "split": split, "known": False, "correct": False,
                      "confidence": c.confidence, "novelty": c.novelty} for c in res]
        if ck.name.endswith("fold0.pt"):
            dep = torch.load(deployed_ckpt, map_location="cpu", weights_only=False)
            dep["prototypes"] = clf.prototypes
            torch.save(dep, deployed_ckpt)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "novelty_scores.csv", index=False)

    def evaluate(d, t_conf, t_nov):
        named = (d["confidence"] >= t_conf) & (d["novelty"] <= t_nov)
        kn, un = d[d["known"]], d[~d["known"]]
        nk = named[d["known"]]
        cov = float(nk.mean())
        acc = float(kn.loc[nk, "correct"].mean()) if nk.any() else float("nan")
        return {"coverage": cov, "accepted_accuracy": acc,
                "wrong_and_accepted": int((nk & ~kn["correct"]).sum()),
                "unknown_rejection": float((~named[~d["known"]]).mean()), "n_known": len(kn), "n_unknown": len(un)}

    val, test = scores[scores["split"] == "val"], scores[scores["split"] == "test"]
    grid = []
    for tc in THRESHOLDS:
        for tn in np.round(np.arange(0.05, 0.81, 0.025), 3):
            e = evaluate(val, tc, tn)
            grid.append({"conf_threshold": tc, "novelty_threshold": tn, **e})
    g = pd.DataFrame(grid)
    g.to_csv(out / "novelty_grid_val.csv", index=False)
    ok = g[(g["coverage"] >= args.min_coverage) & (g["accepted_accuracy"] >= 0.95)]
    ok = ok if len(ok) else g[g["coverage"] >= args.min_coverage]
    best = ok.loc[(ok["unknown_rejection"] + 0.25 * ok["coverage"]).idxmax()]
    tc, tn = float(best["conf_threshold"]), float(best["novelty_threshold"])
    softmax_only = evaluate(test, tc, 9.0)
    res = {"rule": "maximise unknown rejection (+0.25*coverage) with coverage >= "
                   f"{args.min_coverage} and accepted accuracy >= 95% on validation",
           "conf_threshold": tc, "novelty_threshold": tn,
           "validation": evaluate(val, tc, tn), "test": evaluate(test, tc, tn),
           "test_same_conf_without_novelty": softmax_only}
    (out / "novelty_summary.json").write_text(json.dumps(res, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for known, colour, lab in ((True, "#2a7", "known pills (correctly classified)"), (False, "#d33", "unknown pill types")):
            d = test[(test["known"] == known) & ((test["correct"]) | (~test["known"]))]
            ax.scatter(d["novelty"], d["confidence"], s=18, c=colour, alpha=0.7, label=lab)
        wrong = test[test["known"] & ~test["correct"]]
        ax.scatter(wrong["novelty"], wrong["confidence"], s=40, marker="x", c="k", label="known pills, wrong class")
        ax.axhline(tc, ls="--", c="grey", lw=1)
        ax.axvline(tn, ls="--", c="grey", lw=1)
        ax.set_xlabel("novelty = 1 - cosine similarity to nearest class prototype")
        ax.set_ylabel("softmax confidence")
        ax.set_title("Test photos: named only in the top-left box")
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "novelty_vs_confidence.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)
    print("\nNovelty rule:", json.dumps(res, indent=2))
    return tc, tn


if __name__ == "__main__":
    main()
