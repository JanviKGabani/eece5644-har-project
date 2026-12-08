"""Convert the raw UCI HAR text files into clean CSVs and run integrity checks.

Usage: python -I scripts/build_csv.py
Reads  data/raw/UCI HAR Dataset/
Writes data/processed/{train,test,har_full,feature_names,duplicate_columns}.csv
       data/processed/data_quality_report.txt  (everything printed below)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "UCI HAR Dataset"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

_report = []


def log(*parts):
    """Print and keep a copy, so the saved report holds exactly what was printed."""
    line = " ".join(str(p) for p in parts)
    print(line)
    _report.append(line)


# Feature names: features.txt repeats some names (the bandsEnergy features),
# so append the original 1-based index to any repeated name to keep columns unique.
feat = pd.read_csv(RAW / "features.txt", sep=r"\s+", header=None, names=["index", "original_name"])
dup_mask = feat["original_name"].duplicated(keep=False)
feat["column_name"] = np.where(
    dup_mask, feat["original_name"] + "__" + feat["index"].astype(str), feat["original_name"]
)
assert feat["column_name"].is_unique

labels = pd.read_csv(RAW / "activity_labels.txt", sep=r"\s+", header=None,
                     names=["activity_id", "activity"]).set_index("activity_id")["activity"]


def load_split(split: str) -> pd.DataFrame:
    X = pd.read_csv(RAW / split / f"X_{split}.txt", sep=r"\s+", header=None, dtype=np.float64)
    y = pd.read_csv(RAW / split / f"y_{split}.txt", header=None).iloc[:, 0]
    s = pd.read_csv(RAW / split / f"subject_{split}.txt", header=None).iloc[:, 0]
    assert len(X) == len(y) == len(s), f"{split}: row counts differ"
    X.columns = feat["column_name"].tolist()
    meta = pd.DataFrame({"subject": s, "activity_id": y, "activity": y.map(labels), "split": split})
    return pd.concat([meta, X], axis=1)


train, test = load_split("train"), load_split("test")
full = pd.concat([train, test], ignore_index=True)

# ---------- integrity checks (printed, not assumed) ----------
feature_cols = feat["column_name"].tolist()
log("=== Shapes ===")
log(f"train: {train.shape}  test: {test.shape}  full: {full.shape}")
log(f"feature columns: {len(feature_cols)}")
log(f"feature names repeated in features.txt: {dup_mask.sum()} columns "
      f"({feat.loc[dup_mask, 'original_name'].nunique()} distinct names) -> suffixed with index")

log("\n=== Subjects ===")
tr_s, te_s = set(train.subject), set(test.subject)
log(f"train subjects ({len(tr_s)}): {sorted(tr_s)}")
log(f"test  subjects ({len(te_s)}): {sorted(te_s)}")
log(f"overlap between train and test subjects: {sorted(tr_s & te_s)}")

log("\n=== Missing / non-finite values ===")
vals = full[feature_cols].to_numpy()
log(f"NaN: {np.isnan(vals).sum()}  inf: {np.isinf(vals).sum()}  unmapped labels: {full.activity.isna().sum()}")
log(f"feature value range: min {vals.min():.4f}, max {vals.max():.4f}")

log("\n=== Duplicates ===")
log(f"fully duplicated rows (features only): {full.duplicated(subset=feature_cols).sum()}")
const = [c for c in feature_cols if full[c].nunique() == 1]
log(f"constant feature columns: {len(const)}")
same = full[feature_cols].T.duplicated()
log(f"feature columns identical to an earlier column: {int(same.sum())}")
# Kept in the CSVs (the published 561-feature baseline uses them all); listed
# here so a pipeline can drop them later if wanted.
first_seen = {}
dup_rows = []
for c in feature_cols:
    key = full[c].to_numpy().tobytes()
    if key in first_seen:
        dup_rows.append({"duplicate_column": c, "same_values_as": first_seen[key]})
    else:
        first_seen[key] = c
dup_cols = pd.DataFrame(dup_rows)
assert len(dup_cols) == int(same.sum())
log(dup_cols.to_string(index=False))

log("\n=== Class balance (windows) ===")
bal = pd.crosstab(full.activity, full.split, margins=True)
bal["share_%"] = (100 * bal["All"] / len(full)).round(2)
log(bal)

log("\n=== Windows per subject ===")
per_subj = full.groupby("subject").size()
log(f"min {per_subj.min()} (subject {per_subj.idxmin()}), max {per_subj.max()} "
      f"(subject {per_subj.idxmax()}), mean {per_subj.mean():.1f}")

log("\n=== Near-duplicate features (|Pearson r| > 0.99, exact copies excluded) ===")
dup_set = set(dup_cols["duplicate_column"])
kept = [c for c in feature_cols if c not in dup_set]
r = np.abs(np.corrcoef(full[kept].to_numpy(), rowvar=False))
iu = np.triu_indices_from(r, k=1)
log(f"pairs among the {len(kept)} non-copy features: {(r[iu] > 0.99).sum()} with |r| > 0.99, "
    f"{(r[iu] > 0.95).sum()} with |r| > 0.95")

log("\n=== How the authors' [-1, 1] scaling relates to the split ===")
# README says only "Features are normalized and bounded within [-1,1]".
# If the scaling used training data only, test values could fall outside [-1, 1]
# and training values would hit exactly -1 and 1 for every feature.
Xtr, Xte = train[feature_cols], test[feature_cols]
log(f"features whose train min is exactly -1: {(Xtr.min() == -1).sum()} / 561; "
    f"train max exactly 1: {(Xtr.max() == 1).sum()} / 561")
log(f"features whose test min is exactly -1: {(Xte.min() == -1).sum()} / 561; "
    f"test max exactly 1: {(Xte.max() == 1).sum()} / 561")
log(f"test values outside [-1, 1]: {int(((Xte < -1) | (Xte > 1)).to_numpy().sum())}")
Xall = full[feature_cols]
log(f"features whose min over train+test is exactly -1: {(Xall.min() == -1).sum()} / 561; "
    f"max exactly 1: {(Xall.max() == 1).sum()} / 561")
log(f"features where -1 or 1 is reached ONLY by test windows: "
    f"{int(((Xtr.min() > -1) & (Xte.min() == -1)).sum() + ((Xtr.max() < 1) & (Xte.max() == 1)).sum())}")
n_edge = int((Xall.abs() == 1).to_numpy().sum())
log(f"feature values sitting exactly at -1 or 1: {n_edge} of {Xall.size} "
    f"({100 * n_edge / Xall.size:.2f}%)")

# ---------- write ----------
train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)
full.to_csv(OUT / "har_full.csv", index=False)
feat.to_csv(OUT / "feature_names.csv", index=False)
dup_cols.to_csv(OUT / "duplicate_columns.csv", index=False)

log("\n=== Round-trip check (re-read the written CSVs) ===")
for name, df in [("train.csv", train), ("test.csv", test), ("har_full.csv", full)]:
    back = pd.read_csv(OUT / name)
    same_vals = np.array_equal(back[feature_cols].to_numpy(), df[feature_cols].to_numpy())
    same_meta = back[["subject", "activity_id", "activity", "split"]].equals(
        df[["subject", "activity_id", "activity", "split"]].reset_index(drop=True))
    log(f"{name}: columns match {list(back.columns) == list(df.columns)}, "
        f"feature values bit-identical {same_vals}, metadata identical {same_meta}")
    assert same_vals and same_meta

log(f"\nWrote CSVs to {OUT}")
(OUT / "data_quality_report.txt").write_text("\n".join(_report) + "\n")
