"""One place for the team to load the cleaned UCI HAR data.

    from load_har import load_har
    X_train, y_train, groups_train, X_test, y_test, groups_test = load_har()

X_*      : DataFrame of the 561 features (or 540 with drop_exact_copies=True)
y_*      : Series of activity names (WALKING, ..., LAYING)
groups_* : Series of subject ids -> pass to GroupKFold / cross_val_score(groups=...)

The features are NOT re-scaled here on purpose: put StandardScaler / PCA / LDA
inside an sklearn Pipeline so they are fit on training folds only.
"""
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
META = ["subject", "activity_id", "activity", "split"]
ACTIVITY_ORDER = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]


def load_har(drop_exact_copies: bool = False, label: str = "activity"):
    """Return X_train, y_train, groups_train, X_test, y_test, groups_test.

    label: "activity" for names, "activity_id" for integers 1-6.
    drop_exact_copies: drop the 21 columns listed in duplicate_columns.csv.
    """
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    feats = [c for c in train.columns if c not in META]
    if drop_exact_copies:
        drop = set(pd.read_csv(PROCESSED / "duplicate_columns.csv")["duplicate_column"])
        feats = [c for c in feats if c not in drop]
    return (train[feats], train[label], train["subject"],
            test[feats], test[label], test["subject"])


if __name__ == "__main__":
    for copies in (False, True):
        Xtr, ytr, gtr, Xte, yte, gte = load_har(drop_exact_copies=copies)
        print(f"drop_exact_copies={copies}: X_train {Xtr.shape}, X_test {Xte.shape}, "
              f"train subjects {gtr.nunique()}, test subjects {gte.nunique()}")
