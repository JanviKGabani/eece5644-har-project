# EECE 5644 — Dimensionality Reduction for Human Activity Recognition

Team: Tuhin Subhra De, Janvi Gabani, Anubhav Tiwari.

We study how many dimensions a classifier actually needs on the UCI HAR smartphone dataset. The plan:
- sweep PCA dimensions and compare against LDA, for logistic regression, linear SVM, RBF SVM and a small MLP
- evaluate subject-wise, with the scaler, PCA and LDA fit inside each training fold
- report macro-F1 with 95% bootstrap confidence intervals

## Repository layout

```
data/
  README.md              data dictionary, cleaning steps, caveats  ← read first
  processed/             cleaned CSVs + data quality report
scripts/
  build_csv.py           rebuilds data/processed/ from the raw UCI download
  load_har.py            load_har() -> X, y, subject groups for train and test
```

## Quick start

```python
import sys; sys.path.append("scripts")
from load_har import load_har
X_train, y_train, groups_train, X_test, y_test, groups_test = load_har()
```

Requires Python 3 with `pandas` and `numpy`.

## Rebuilding the data from scratch

The raw download isn't committed. To rebuild:

```bash
mkdir -p data/raw && cd data/raw
curl -L -o uci_har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
unzip uci_har.zip && unzip "UCI HAR Dataset.zip" && cd ../..
python3 -I scripts/build_csv.py
```

## Data source and license

UCI Machine Learning Repository: *Human Activity Recognition Using Smartphones*,
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones.
UCI distributes it under CC BY 4.0. Publications must cite:

> Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. In *Proc. ESANN 2013*, pp. 437–442.

The files in `data/processed/` are a reformatted copy of that dataset. The values are unchanged; only the layout and column names differ.
