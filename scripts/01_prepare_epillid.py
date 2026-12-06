#!/usr/bin/env python3
"""Week 1 -- explore ePillID, select 10-20 pill types, and split the data into folds.

What the real data looks like (checked on ePillID_data v1.0, 13,532 images / 4,902 pill types):
  * every pill type has 2 reference images (front + back, clean studio photos)
  * at most 5 consumer photos (real phone photos); 425 types have exactly 5
So each class has at most 7 images. A single fixed test split would hold ONE photo per class,
which makes accuracy jump in 10% steps for 10 classes. Instead, consumer photos are assigned to
K folds (default 5) and the classifier is trained K times, each fold serving once as the test
set ("rotating hold-out"). Every consumer photo is then tested exactly once, by a model that never
saw it -- 50 test predictions for 10 classes instead of 10.

Split rule (per class):
  * reference images                -> always training (fold = -1)
  * consumer photos                 -> fold 0..K-1
  * for test fold k:  test = fold k, validation = fold (k+1) mod K, train = everything else
The `split` column in splits.csv is the default rotation (k = 0); 04_train_classifier.py --cv
runs all K rotations.

Class choice: among pill types with >= --min-consumer consumer photos and both sides, pick
--num-classes at random with a fixed seed (no cherry-picking), or pass --classes explicitly.

Usage
-----
python scripts/01_prepare_epillid.py --data-root /content/ePillID_data --num-classes 10
python scripts/01_prepare_epillid.py --data-root ... --classes 00093-0148-01_4629A34D,...
python scripts/01_prepare_epillid.py --data-root ePillID_data/ePillID_data \
        --own-manifest data/own_pills/own_crops.csv      # + team pill types (01a_crop_own_pills.py)

Team pill types (--own-manifest): the crops made by 01a_crop_own_pills.py are added as NEW pill
types next to the randomly chosen ePillID ones. Their 2 close-ups are reference images (always
training); their other crops are spread over the folds BY SOURCE PHOTO, so crops cut from the same
photo never end up in both train and test. A separate random generator is used for them, so the
ePillID classes, their folds and the unknown-pill set are exactly the same as without them.

Outputs (default: data/epillid_subset/)
  class_stats.csv       images per pill type for the whole dataset
  selected_classes.csv  chosen classes, image counts and NDCs (input to 06_build_lookup.py)
  splits.csv            image_path, class_key, fold, split, is_ref, is_front, source
  summary.md            table to paste into the report
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def find_all_csv(data_root: Path) -> Path:
    hits = sorted(glob.glob(str(data_root / "folds" / "**" / "*_all.csv"), recursive=True))
    if not hits:
        sys.exit(f"Could not find a *_all.csv under {data_root/'folds'}. Pass --all-csv explicitly.")
    base = [h for h in hits if f"{os.sep}base{os.sep}" in h]
    return Path((base or hits)[0])


def ndc_candidates(row) -> str:
    """Product NDCs to try in DailyMed, best guess first.

    ePillID pilltype_id looks like '51285-0092-87_BE305F72' (labeler-product-package_hash), which
    gives the product NDC '51285-0092' directly. The integer label_code_id/prod_code_id columns lose
    leading zeros, so they are only used as a fallback."""
    cands = []
    m = re.match(r"^(\d{4,5})-(\d{3,4})(?:-(\d{1,2}))?", str(row.name if hasattr(row, "name") else ""))
    if m:
        cands.append(f"{m.group(1)}-{m.group(2)}")
    if "label_code_id" in row and "prod_code_id" in row and not pd.isna(row["label_code_id"]):
        lab, prod = int(row["label_code_id"]), int(row["prod_code_id"])
        cands += [f"{lab:05d}-{prod:04d}", f"{lab:05d}-{prod:03d}", f"{lab:04d}-{prod:04d}"]
    return ";".join(dict.fromkeys(cands))


def load_epillid(data_root: Path, all_csv: Path, img_dir: str) -> pd.DataFrame:
    df = pd.read_csv(all_csv)
    need = {"image_path", "pilltype_id", "is_ref"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"{all_csv} is missing columns {missing}. Columns found: {list(df.columns)}")
    df["is_ref"] = to_bool(df["is_ref"])
    df["is_front"] = to_bool(df["is_front"]) if "is_front" in df else np.nan
    df["class_key"] = df["pilltype_id"].astype(str)
    df["abs_path"] = df["image_path"].apply(lambda p: str((data_root / img_dir / p).resolve()))
    return df


def class_statistics(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("class_key")
    stats = pd.DataFrame({
        "n_images": g.size(),
        "n_reference": g["is_ref"].sum().astype(int),
        "n_consumer": (~df["is_ref"]).groupby(df["class_key"]).sum().astype(int),
    })
    if df["is_front"].notna().any():
        stats["n_front"] = df[df["is_front"] == True].groupby("class_key").size()  # noqa: E712
        stats["n_back"] = df[df["is_front"] == False].groupby("class_key").size()  # noqa: E712
        stats = stats.fillna(0).astype({"n_front": int, "n_back": int})
    first = df.groupby("class_key").first()
    stats["ndc_candidates"] = first.apply(ndc_candidates, axis=1)
    return stats.sort_values(["n_consumer", "n_images"], ascending=False)


def assign_folds(rows: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.Series:
    fold = pd.Series(-1, index=rows.index, dtype=int)
    cons = rows.index[~rows["is_ref"].values].to_numpy().copy()
    rng.shuffle(cons)
    for i, idx in enumerate(cons):
        fold[idx] = i % k
    return fold


def assign_folds_grouped(rows: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.Series:
    """Like assign_folds, but all crops of one scene (`group`, else source photo) get the same fold."""
    fold = pd.Series(-1, index=rows.index, dtype=int)
    cons = rows[~rows["is_ref"].values]
    key = cons["group"] if "group" in cons and cons["group"].notna().any() else cons["source_photo"]
    groups = key.fillna(pd.Series(cons.index.astype(str), index=cons.index)).astype(str).to_numpy()
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    g2f = {g: i % k for i, g in enumerate(uniq)}
    for idx, g in zip(cons.index, groups):
        fold[idx] = g2f[g]
    return fold


def load_own_manifest(path: Path) -> pd.DataFrame:
    """own_crops.csv from 01a_crop_own_pills.py -> rows shaped like the ePillID frame."""
    m = pd.read_csv(path, dtype={"class_key": str, "source_photo": str, "group": str})
    need = {"image_path", "class_key", "is_ref"}
    if need - set(m.columns):
        sys.exit(f"{path} is missing columns {need - set(m.columns)}")
    m["is_ref"] = to_bool(m["is_ref"])
    m["is_front"] = m["is_front"].map(lambda v: np.nan if pd.isna(v) else str(v).strip().lower() in ("true", "1"))
    m["abs_path"] = m["image_path"].apply(lambda p: str(Path(p).resolve()))
    m["source"] = np.where(m["is_ref"], "own_reference", "own_consumer")
    if "source_photo" not in m:
        m["source_photo"] = np.nan
    missing = ~m["abs_path"].apply(os.path.exists)
    if missing.any():
        print(f"WARNING: {missing.sum()} own images not found; they are dropped.")
        m = m[~missing]
    return m


def split_for_fold(fold: pd.Series, test_fold: int, k: int) -> pd.Series:
    val_fold = (test_fold + 1) % k
    return pd.Series(np.where(fold == test_fold, "test", np.where(fold == val_fold, "val", "train")),
                     index=fold.index)


def add_own_crops(own_dir: Path, classes: list[str]) -> pd.DataFrame:
    """Optional team photos stored as own_dir/<class_key>/*.jpg; treated like consumer photos."""
    rows = []
    for c in classes:
        for p in sorted((own_dir / c).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"abs_path": str(p.resolve()), "class_key": c, "is_ref": False, "is_front": np.nan,
                             "source": "own"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="unzipped ePillID_data folder")
    ap.add_argument("--all-csv", help="defaults to folds/**/base/*_all.csv")
    ap.add_argument("--img-dir", default="classification_data")
    ap.add_argument("--num-classes", type=int, default=10, help="plan: 10-20")
    ap.add_argument("--min-consumer", type=int, default=5, help="min consumer photos per class")
    ap.add_argument("--folds", type=int, default=5, help="consumer-photo folds for rotating hold-out")
    ap.add_argument("--classes", help="comma-separated pilltype_ids instead of random selection")
    ap.add_argument("--own-crops", help="optional extra team photos of the CHOSEN ePillID types: <dir>/<class_key>/*.jpg")
    ap.add_argument("--own-manifest", help="own_crops.csv from 01a_crop_own_pills.py: team pill types added as NEW classes")
    ap.add_argument("--unknown-classes", type=int, default=20,
                    help="non-selected pill types whose consumer photos act as 'unknown medication' "
                         "crops (half the types for threshold tuning, the other half for testing)")
    ap.add_argument("--out", default=str(ROOT / "data" / "epillid_subset"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    all_csv = Path(args.all_csv) if args.all_csv else find_all_csv(data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = load_epillid(data_root, all_csv, args.img_dir)
    exists = df["abs_path"].apply(os.path.exists)
    if (~exists).any():
        print(f"WARNING: {(~exists).sum()} of {len(df)} image files not found; they are dropped.")
        df = df[exists]

    stats = class_statistics(df)
    stats.to_csv(out / "class_stats.csv")
    print(f"ePillID: {len(df)} images, {len(stats)} pill types "
          f"({int(df['is_ref'].sum())} reference / {int((~df['is_ref']).sum())} consumer)")
    print("Pill types by number of consumer photos:")
    print(stats["n_consumer"].value_counts().sort_index(ascending=False).to_string())

    if args.classes:
        chosen = [c.strip() for c in args.classes.split(",") if c.strip()]
        unknown = set(chosen) - set(stats.index)
        if unknown:
            sys.exit(f"Unknown pilltype_ids: {sorted(unknown)}")
    else:
        eligible = stats[stats["n_consumer"] >= args.min_consumer]
        if "n_front" in stats:
            eligible = eligible[(eligible["n_front"] > 0) & (eligible["n_back"] > 0)]
        print(f"{len(eligible)} pill types have >= {args.min_consumer} consumer photos and both sides")
        if len(eligible) < args.num_classes:
            print(f"WARNING: only {len(eligible)} eligible classes; lower --min-consumer or add --own-crops.")
        idx = rng.permutation(len(eligible))[: args.num_classes]
        chosen = sorted(eligible.index[idx])

    sub = df[df["class_key"].isin(chosen)].copy()
    sub["source"] = np.where(sub["is_ref"], "epillid_reference", "epillid_consumer")
    if args.own_crops:
        own = add_own_crops(Path(args.own_crops), chosen)
        if len(own):
            print(f"Adding {len(own)} team photos from {args.own_crops}")
            sub = pd.concat([sub, own], ignore_index=True)

    sub["fold"] = -1
    for _, rows in sub.groupby("class_key"):
        sub.loc[rows.index, "fold"] = assign_folds(rows, args.folds, rng)

    own_keys: list[str] = []
    own_stats = None
    if args.own_manifest:
        own_df = load_own_manifest(Path(args.own_manifest))
        clash = sorted(set(own_df["class_key"]) & set(stats.index))
        if clash:
            sys.exit(f"Own class_key(s) clash with ePillID pill types: {clash}")
        own_keys = sorted(own_df["class_key"].unique())
        own_rng = np.random.default_rng(args.seed + 1)  # separate stream: ePillID folds/unknowns unchanged
        own_df = own_df.reset_index(drop=True)
        own_df["fold"] = -1
        for ck, rows in own_df.groupby("class_key"):
            own_df.loc[rows.index, "fold"] = assign_folds_grouped(rows, args.folds, own_rng)
            gcol = "group" if "group" in rows and rows["group"].notna().any() else "source_photo"
            n_ph = rows.loc[~rows["is_ref"], gcol].nunique()
            if n_ph < args.folds:
                print(f"WARNING: {ck} has only {n_ph} scene(s)/photo(s) (< {args.folds} folds); "
                      f"some test folds will have none of this pill. Take more photos.")
        print(f"Adding {len(own_keys)} team pill types ({len(own_df)} images) from {args.own_manifest}")
        sub = pd.concat([sub, own_df[["abs_path", "class_key", "is_ref", "is_front", "source", "fold"]]],
                        ignore_index=True)
        g = own_df.groupby("class_key")
        own_stats = pd.DataFrame({
            "n_images": g.size(),
            "n_reference": g["is_ref"].sum().astype(int),
            "n_consumer": (~own_df["is_ref"]).groupby(own_df["class_key"]).sum().astype(int),
        })
        if "n_front" in stats:
            own_stats["n_front"] = own_df[own_df["is_front"] == True].groupby("class_key").size()  # noqa: E712
            own_stats["n_back"] = own_df[own_df["is_front"] == False].groupby("class_key").size()  # noqa: E712
            own_stats = own_stats.fillna(0).astype({"n_front": int, "n_back": int})
        own_stats["ndc_candidates"] = ""  # Canadian products: DIN, not NDC -- not looked up by 06_build_lookup.py
    sub["split"] = split_for_fold(sub["fold"], 0, args.folds)

    splits = sub[["abs_path", "class_key", "fold", "split", "is_ref", "is_front", "source"]].rename(
        columns={"abs_path": "image_path"})
    splits.to_csv(out / "splits.csv", index=False)

    if args.unknown_classes > 0:
        pool = stats[(stats["n_consumer"] >= 3) & (~stats.index.isin(chosen))].index
        unk = list(np.array(pool)[rng.permutation(len(pool))[: args.unknown_classes]])
        half = len(unk) // 2
        u = df[df["class_key"].isin(unk) & ~df["is_ref"]][["abs_path", "class_key"]].rename(
            columns={"abs_path": "image_path"})
        u["split"] = np.where(u["class_key"].isin(unk[:half]), "val", "test")
        u.to_csv(out / "unknown.csv", index=False)
        print(f"Unknown-pill crops: {len(u)} photos of {len(unk)} non-selected pill types -> {out/'unknown.csv'} "
              f"(val {int((u['split'] == 'val').sum())}, test {int((u['split'] == 'test').sum())})")

    sel = stats.loc[chosen].copy()
    if own_stats is not None:
        sel = pd.concat([sel, own_stats[sel.columns.intersection(own_stats.columns)]])
    sel["n_train_default"] = splits[splits["split"] == "train"].groupby("class_key").size().reindex(sel.index).fillna(0).astype(int)
    sel["ndc_candidates"] = sel["ndc_candidates"].fillna("")
    sel.index.name = "class_key"
    sel.to_csv(out / "selected_classes.csv")

    with open(out / "summary.md", "w") as f:
        f.write(f"# ePillID subset: {len(chosen)} pill types" + (f" + {len(own_keys)} team pill types" if own_keys else "") + "\n\n")
        f.write(f"Source `{all_csv.name}`; random selection among eligible classes (seed {args.seed}); "
                f"{args.folds}-fold rotating hold-out over consumer photos.\n\n")
        cols = ["n_reference", "n_consumer", "ndc_candidates"]
        try:
            f.write(sel[cols].to_markdown())
        except ImportError:
            f.write(sel[cols].to_string())
        f.write(f"\n\nTotal images: {len(splits)} ({int(splits['is_ref'].sum())} reference, "
                f"{int((~splits['is_ref']).sum())} consumer)\n")
    print(f"\nSelected {len(chosen)} ePillID + {len(own_keys)} team classes -> {out/'selected_classes.csv'}")
    print(sel[["n_reference", "n_consumer", "ndc_candidates"]].to_string())
    print(f"Splits -> {out/'splits.csv'}  (default rotation: {splits['split'].value_counts().to_dict()})")


if __name__ == "__main__":
    main()
