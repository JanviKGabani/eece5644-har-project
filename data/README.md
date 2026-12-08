# UCI HAR — cleaned data

Source: UCI Machine Learning Repository, *Human Activity Recognition Using Smartphones*
(https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
Cite: Anguita et al. (2013), Proc. ESANN, pp. 437–442.

Rebuild everything from the raw download (also rewrites `processed/data_quality_report.txt`):

```bash
python3 -I scripts/build_csv.py
```

The numbers in this README come from `processed/data_quality_report.txt`. If you change the build, check them again.

## Files in `processed/`

| File | What it is |
|---|---|
| `train.csv` | 7,352 windows from the 21 training subjects |
| `test.csv` | 2,947 windows from the 9 test subjects |
| `har_full.csv` | Both of the above stacked (10,299 rows), with a `split` column |
| `feature_names.csv` | `index` (1–561, as in `features.txt`), `original_name`, `column_name` used in the CSVs |
| `duplicate_columns.csv` | The 21 feature columns that are exact copies of another column |
| `data_quality_report.txt` | Full output of every check the build runs |

## Columns (565)

| Column | Type | Meaning |
|---|---|---|
| `subject` | int 1–30 | Volunteer ID. **Use this as `groups` for subject-wise CV.** |
| `activity_id` | int 1–6 | 1 WALKING, 2 WALKING_UPSTAIRS, 3 WALKING_DOWNSTAIRS, 4 SITTING, 5 STANDING, 6 LAYING |
| `activity` | str | Same label as text. The dataset spells lying as `LAYING`. |
| `split` | str | `train` or `test`: the official subject-wise split |
| 561 feature columns | float in [−1, 1] | Hand-engineered features from `features.txt`. See `raw/UCI HAR Dataset/features_info.txt`. |

## Loading

```python
import sys; sys.path.append("scripts")
from load_har import load_har
X_train, y_train, groups_train, X_test, y_test, groups_test = load_har()            # 561 features
# load_har(drop_exact_copies=True) gives 540 features
```

## What cleaning was done

- Features, labels and subject IDs were joined row by row. Row counts match in every file.
- Activity IDs were mapped to names, and every label mapped.
- **Repeated feature names.** `features.txt` reuses 42 names across 126 columns (the `bandsEnergy()` features). To keep each column name unique, a repeated name gets its original index appended, e.g. `fBodyAcc-bandsEnergy()-1,8__303`.
- **Values are not changed:** no rows dropped, no imputation, no re-scaling. The CSVs re-read bit-for-bit identical to the raw text.

## Checks (all passed)

- No missing or infinite values, no duplicated rows, no constant columns.
- Train and test subjects don't overlap. Train subjects: 1 3 5 6 7 8 11 14 15 16 17 19 21 22 23 25 26 27 28 29 30. Test subjects: 2 4 9 10 12 13 18 20 24.
- Classes are fairly balanced, from 13.65% (WALKING_DOWNSTAIRS) to 18.88% (LAYING). Each subject has between 281 and 409 windows.

## Things the analysis should know

1. **21 exact-copy features.** These are kept so the 561-feature baseline matches the literature. Fourteen `tGravityAccMag-*` columns equal the matching `tBodyAccMag-*` column, and seven `*Mag-sma()` columns equal `*Mag-mean()`. The pairs are listed in `duplicate_columns.csv`.
2. **Strong redundancy.** Among the 540 features left after removing the copies, 159 pairs have |r| > 0.99 and 1,688 pairs have |r| > 0.95. That's the redundancy the PCA sweep should pick up.
3. **The authors' [−1, 1] scaling appears to use train + test together.** Every feature's minimum over all 10,299 windows is exactly −1 and its maximum exactly 1. For 204 of these minimums and maximums, the value is reached only in the test set. Scaling fit on training data alone would not produce that. This is a small leak of test-set range information, built into the provided features. It can't be undone without recomputing the features from the raw signals. Our own scaler, PCA and LDA are still fit inside each training fold. **Mention it as a limitation in the report.**
4. **1.29% of feature values sit exactly at −1 or 1** (74,597 of 5,777,739), which points to clipping at the bounds.
5. **Windows overlap by 50%** (README: 2.56 s windows, 128 readings). Neighbouring windows from the same subject share half their samples. That's why CV must be grouped by `subject`, never a random k-fold.
6. **Raw 50 Hz signals** are in `raw/UCI HAR Dataset/{train,test}/Inertial Signals/` if anyone needs them. They aren't converted.
