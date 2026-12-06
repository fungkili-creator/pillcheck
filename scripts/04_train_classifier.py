#!/usr/bin/env python3
"""Week 2 -- train and evaluate the pill recognition model on the selected ePillID classes.

--arch efficientnet_b0   ImageNet-pretrained EfficientNet-B0, fine-tuned (main model, plan 6.2)
--arch scratch_cnn       small CNN trained from scratch (baseline)
--arch knn_colour_shape  classical colour + shape k-NN, ported from pill_pipeline.ipynb (baseline)

CNN training: warm-up epochs with the pretrained backbone frozen (head only), then full
fine-tuning with AdamW + cosine schedule, label smoothing and class-balanced sampling. The epoch
with the best validation accuracy is kept, then a temperature is fitted on the validation logits
so the confidence used for "Uncertain" is better calibrated.

Evaluation: with --cv the model is trained once per consumer-photo fold (see
01_prepare_epillid.py) and every consumer photo is tested exactly once by a model that never saw
it; metrics are computed on the pooled predictions and per fold (mean +- std). Without --cv a
single rotation is run (--test-fold, default 0).

Usage
-----
python scripts/04_train_classifier.py --arch efficientnet_b0 --cv
python scripts/04_train_classifier.py --arch scratch_cnn --cv --epochs 40 --lr 1e-3
python scripts/04_train_classifier.py --arch knn_colour_shape --cv

Outputs
  models/classifier/<arch>_best.pt (.pkl for k-NN)   deployable model (rotation 0)
  models/classifier/<arch>_fold<k>.pt                per-fold models (--cv)
  reports/classifier/<arch>/metrics.json, classification_report.csv, confusion_matrix.png,
                            val_predictions.csv, test_predictions.csv, history_fold<k>.csv
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TORCH_ARCHS = {"efficientnet_b0", "scratch_cnn"}


# ----------------------------------------------------------------------------- helpers
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def split_for_fold(fold: pd.Series, test_fold: int, k: int) -> pd.Series:
    val_fold = (test_fold + 1) % k
    return pd.Series(np.where(fold == test_fold, "test", np.where(fold == val_fold, "val", "train")),
                     index=fold.index)


def frame_from_probs(df: pd.DataFrame, probs: np.ndarray, class_keys) -> pd.DataFrame:
    order = np.argsort(-probs, 1)
    out = df[["image_path", "class_key"]].reset_index(drop=True).copy()
    out["pred"] = [class_keys[i] for i in order[:, 0]]
    out["confidence"] = probs[np.arange(len(probs)), order[:, 0]]
    second = probs[np.arange(len(probs)), order[:, 1]] if probs.shape[1] > 1 else 0
    out["margin"] = out["confidence"] - second
    out["correct"] = out["pred"] == out["class_key"]
    return out


def save_confusion(y_true, y_pred, labels, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * n + 3), max(4, 0.5 * n + 2)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(n), names, fontsize=7)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- CNN training
class CropDataset:
    def __init__(self, df: pd.DataFrame, class_to_idx: dict, transform):
        self.paths = df["image_path"].tolist()
        self.labels = [class_to_idx[c] for c in df["class_key"]]
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def run_epoch(model, loader, device, criterion=None, optimizer=None):
    import torch

    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum, logits_all, y_all = 0, 0, 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if criterion is not None:
                loss = criterion(logits, y)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                loss_sum += float(loss.detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
            logits_all.append(logits.detach().cpu())
            y_all.append(y.cpu())
    return loss_sum / max(1, total), correct / max(1, total), torch.cat(logits_all), torch.cat(y_all)


def fit_temperature(logits, labels) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar minimising validation NLL."""
    import torch

    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / t.clamp(min=0.05), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def train_cnn(args, d: pd.DataFrame, class_keys, ckpt_path: Path, hist_path: Path):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    from pillcheck.classifier import IMAGENET_MEAN, IMAGENET_STD, build_transforms
    from pillcheck.models import backbone_parameters, build_model

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    c2i = {c: i for i, c in enumerate(class_keys)}
    tr, va, te = (d[d["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    train_ds = CropDataset(tr, c2i, build_transforms(args.img_size, train=True))
    eval_tf = build_transforms(args.img_size, train=False)
    n = len(train_ds) * args.repeat_train
    if args.no_balanced_sampler:
        sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=n)
    else:
        freq = tr["class_key"].map(tr["class_key"].value_counts())
        sampler = WeightedRandomSampler((1.0 / freq).tolist(), num_samples=n, replacement=True)
    kw = dict(num_workers=args.workers, pin_memory=device.startswith("cuda"))
    train_dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, **kw)
    val_dl = DataLoader(CropDataset(va, c2i, eval_tf), batch_size=args.batch, **kw)
    test_dl = DataLoader(CropDataset(te, c2i, eval_tf), batch_size=args.batch, **kw) if len(te) else None

    pretrained = not args.no_pretrained and args.arch == "efficientnet_b0"
    model = build_model(args.arch, len(class_keys), pretrained=pretrained).to(device)
    frozen = backbone_parameters(model, args.arch) if pretrained and args.warmup_epochs > 0 else []
    for p in frozen:
        p.requires_grad = False
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_acc, best_loss, bad, history = -1.0, float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        if frozen and epoch == args.warmup_epochs + 1:
            for p in frozen:
                p.requires_grad = True
        t0 = time.time()
        tl, ta, _, _ = run_epoch(model, train_dl, device, criterion, optimizer)
        vl, vacc, _, _ = run_epoch(model, val_dl, device, criterion)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": vacc})
        print(f"  epoch {epoch:3d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if vacc > best_acc or (vacc == best_acc and vl < best_loss):
            best_acc, best_loss, bad = vacc, vl, 0
            torch.save({"arch": args.arch, "class_keys": list(class_keys), "img_size": args.img_size,
                        "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "temperature": 1.0,
                        "state_dict": model.state_dict()}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stop (no val improvement for {args.patience} epochs)")
                break
    pd.DataFrame(history).to_csv(hist_path, index=False)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    _, _, val_logits, val_y = run_epoch(model, val_dl, device)
    temperature = fit_temperature(val_logits, val_y)
    ckpt["temperature"] = temperature
    torch.save(ckpt, ckpt_path)
    val_probs = torch.softmax(val_logits / temperature, 1).numpy()
    test_probs = None
    if test_dl is not None:
        _, _, test_logits, _ = run_epoch(model, test_dl, device)
        test_probs = torch.softmax(test_logits / temperature, 1).numpy()
    return val_probs, test_probs, {"temperature": temperature, "best_val_acc": best_acc,
                                   "epochs_run": len(history)}


def train_knn(args, d: pd.DataFrame, class_keys, ckpt_path: Path):
    import cv2

    from pillcheck.classical import ColourShapeKNN

    read = lambda paths: [cv2.imread(p) for p in paths]  # noqa: E731
    tr, va, te = (d[d["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    knn = ColourShapeKNN(k=args.knn_k).fit(read(tr["image_path"]), tr["class_key"])
    knn.save(ckpt_path)

    def probs(df):
        p = knn.predict_proba(read(df["image_path"]))
        full = np.zeros((len(df), len(class_keys)))
        for j, c in enumerate(knn.class_keys):
            full[:, class_keys.index(c)] = p[:, j]
        return full

    return probs(va), probs(te) if len(te) else None, {}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default=str(ROOT / "data" / "epillid_subset" / "splits.csv"))
    ap.add_argument("--lookup", default=str(ROOT / "data" / "lookup" / "drug_lookup.csv"),
                    help="optional; readable names in plots")
    ap.add_argument("--arch", default="efficientnet_b0", choices=sorted(TORCH_ARCHS | {"knn_colour_shape"}))
    ap.add_argument("--cv", action="store_true", help="rotate through all consumer-photo folds")
    ap.add_argument("--test-fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--repeat-train", type=int, default=8,
                    help="passes over the (tiny) train set per epoch, each with fresh augmentation")
    ap.add_argument("--knn-k", type=int, default=3)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-balanced-sampler", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "models" / "classifier"))
    ap.add_argument("--reports", default=str(ROOT / "reports" / "classifier"))
    args = ap.parse_args()

    from sklearn.metrics import classification_report, precision_recall_fscore_support

    from pillcheck.lookup import DrugLookup

    df = pd.read_csv(args.splits, dtype={"class_key": str})
    class_keys = sorted(df["class_key"].unique())
    has_folds = "fold" in df.columns and df["fold"].max() >= 1
    k = int(df["fold"].max()) + 1 if has_folds else 1
    rotations = list(range(k)) if (args.cv and has_folds) else [args.test_fold]
    if args.cv and not has_folds:
        print("splits.csv has no fold column; running the single fixed split")

    out_dir, rep_dir = Path(args.out), Path(args.reports) / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    ext = ".pkl" if args.arch == "knn_colour_shape" else ".pt"
    print(f"{args.arch}: {len(class_keys)} classes, rotations {rotations}")

    val_frames, test_frames, fold_info = [], [], []
    for r in rotations:
        set_seed(args.seed + r)
        d = df.copy()
        if has_folds:
            d["split"] = split_for_fold(d["fold"], r, k)
        n = d["split"].value_counts().to_dict()
        print(f"-- rotation {r}: train {n.get('train', 0)} | val {n.get('val', 0)} | test {n.get('test', 0)}")
        if n.get("val", 0) == 0:
            raise SystemExit("validation split is empty; rerun 01_prepare_epillid.py")
        ckpt = out_dir / f"{args.arch}_fold{r}{ext}"
        if args.arch == "knn_colour_shape":
            vp, tp, info = train_knn(args, d, class_keys, ckpt)
        else:
            vp, tp, info = train_cnn(args, d, class_keys, ckpt, rep_dir / f"history_fold{r}.csv")
        vf = frame_from_probs(d[d["split"] == "val"], vp, class_keys).assign(rotation=r)
        val_frames.append(vf)
        acc = None
        if tp is not None:
            tf = frame_from_probs(d[d["split"] == "test"], tp, class_keys).assign(rotation=r)
            test_frames.append(tf)
            acc = float(tf["correct"].mean())
        fold_info.append({"rotation": r, "test_accuracy": acc, "val_accuracy": float(vf["correct"].mean()), **info})
        print(f"   rotation {r}: val acc {vf['correct'].mean():.3f}" + (f" | test acc {acc:.3f}" if acc is not None else ""))
        if r == rotations[0]:
            shutil.copy(ckpt, out_dir / f"{args.arch}_best{ext}")

    val_all = pd.concat(val_frames, ignore_index=True)
    val_all.to_csv(rep_dir / "val_predictions.csv", index=False)
    metrics = {"arch": args.arch, "num_classes": len(class_keys), "rotations": rotations,
               "deployed_model": str(out_dir / f"{args.arch}_best{ext}"), "per_rotation": fold_info}
    if test_frames:
        test_all = pd.concat(test_frames, ignore_index=True)
        test_all.to_csv(rep_dir / "test_predictions.csv", index=False)
        y_true, y_pred = test_all["class_key"], test_all["pred"]
        p, r_, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=class_keys, average="macro", zero_division=0)
        accs = [f["test_accuracy"] for f in fold_info if f["test_accuracy"] is not None]
        metrics.update({
            "test_accuracy": float((y_true == y_pred).mean()),
            "test_accuracy_mean_over_rotations": float(np.mean(accs)),
            "test_accuracy_std_over_rotations": float(np.std(accs)),
            "test_macro_precision": float(p), "test_macro_recall": float(r_), "test_macro_f1": float(f1),
            "n_test_predictions": int(len(test_all)),
            "mean_confidence_correct": float(test_all.loc[test_all["correct"], "confidence"].mean()) if test_all["correct"].any() else None,
            "mean_confidence_wrong": float(test_all.loc[~test_all["correct"], "confidence"].mean()) if (~test_all["correct"]).any() else None,
        })
        lookup = DrugLookup.from_csv(args.lookup)
        names = [lookup.label(c) if lookup.label(c) != c else c.split("_")[0] for c in class_keys]
        rep = classification_report(y_true, y_pred, labels=class_keys, target_names=names, output_dict=True,
                                    zero_division=0)
        pd.DataFrame(rep).T.to_csv(rep_dir / "classification_report.csv")
        save_confusion(y_true, y_pred, class_keys, names, rep_dir / "confusion_matrix.png",
                       f"{args.arch}: {len(test_all)} held-out consumer photos, acc {metrics['test_accuracy']:.1%}")
    (rep_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k_: v for k_, v in metrics.items() if k_ != "per_rotation"}, indent=2))


if __name__ == "__main__":
    main()
