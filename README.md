# Dimensionality Reduction for Human Activity Recognition

EECE 5644 course project: Tuhin Subhra De, Janvi Gabani, Anubhav Tiwari.

The UCI HAR smartphone dataset comes with 561 hand-engineered features, and many of them are near-duplicates. This project asks how many of those dimensions a classifier actually needs, and whether the answer depends on the type of classifier:

- **RQ1:** Does dimensionality reduction (PCA, LDA) improve activity classification?
- **RQ2:** How many principal components are needed before performance degrades, for each classifier and for each activity?

The study does not report one headline accuracy. It produces macro-F1 vs. dimension curves with confidence intervals under a protocol that guards against leakage.

## Quick start

Requires Python 3.11 or newer (the pinned pandas 3.x needs it; the project was developed on 3.15). Run these from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/main.py --quick  # smoke test, about 10 minutes, writes to results_quick/
python scripts/main.py          # full study, writes to results/
```

The cleaned data is already in `data/processed/`, so no download is needed.

## Running options

| Command | What it does |
|---|---|
| `python scripts/main.py` | Full study: 4 classifiers × 17 reductions = 68 configurations, each tuned by grid search. Expect roughly 1 to 1.5 hours on an 8-core laptop. The RBF SVM and the MLP take the most time. |
| `python scripts/main.py --quick` | Smaller grids and a shorter PCA sweep (k = 2, 10, 50, 561). Checks that everything runs end to end. Its numbers are not final results. |
| `--classifiers logreg linsvm` | Run only some classifiers (`logreg`, `linsvm`, `rbfsvm`, `mlp`). |
| `--reductions none pca_50 lda` | Run only some reductions. `none` is always added, because every comparison is made against it. |
| `--analyze-only` | Skip training. Rebuild the tables, figures and report from the configurations already finished. |
| `--force` | Re-train configurations that already have saved results. |
| `--n-jobs 4` | Limit the number of CPU cores used (the default uses all of them). |
| `-v` / `-vv` | Also show progress inside each configuration's grid search: a few progress lines (`-v`), or a line after every finished fit (`-vv`). |
| `--n-boot 1000` | Change the number of bootstrap resamples (the default is 2000). |

**Progress log.** Every line has a timestamp. Training prints a line when each configuration starts and when it finishes. The start line gives its position and the number of model fits it needs. The finish line gives its scores, the elapsed time and a rough estimate of the time left. That estimate is low early on, because the later classifiers (RBF SVM, MLP) are the slowest. The statistics, figures and report stages announce themselves as they run.

**Runs can be resumed.** Each configuration is saved to `results/runs/` as soon as it finishes. If a run is interrupted, running the same command again skips the finished configurations and continues.

## Method

- **Data:** UCI HAR (Anguita et al., 2013). It has 10,299 windows of 2.56 s, 561 features and six activities: walking, upstairs, downstairs, sitting, standing and lying. The provided split is kept: 21 training subjects and 9 test subjects, with no subject in both.
- **Pipeline:** StandardScaler, then a reducer, then a classifier, built as one scikit-learn `Pipeline`. The scaler, PCA and LDA are therefore re-fit on the training part of every split and never see held-out subjects.
- **Reductions:**
  - none (all 561 features);
  - PCA with k ∈ {2, 5, 10, 20, 50, 100, 150, 200, 300, 561};
  - PCA keeping 90%, 95% or 99% of the variance;
  - LDA (5 dimensions, one fewer than the number of classes);
  - shrinkage LDA;
  - PCA followed by LDA.
- **Classifiers:** L2 logistic regression, linear SVM, RBF SVM and a small MLP.
- **Tuning:** a grid search scored by macro-F1, using 5-fold cross-validation grouped by subject on the training subjects. The test subjects are scored only once, by the final model.
- **Evaluation:**
  - Metrics: macro-F1 (the primary metric), accuracy, per-class F1, confusion matrices, and training and inference time.
  - Uncertainty: 95% bootstrap confidence intervals. Every model is resampled on the same test windows, so each difference between two models has its own paired interval.
  - Paired test: Wilcoxon signed-rank on per-subject macro-F1, with Holm correction.
- **"Degrades"** means macro-F1 is more than 1 point below the same classifier's full-feature score, and the paired 95% interval of the difference lies entirely below 0. The **knee** is the smallest k at which neither that k nor any larger one degrades.

## Outputs

Everything is written to `results/` (or to `results_quick/` with `--quick`):

| Path | Contents |
|---|---|
| `report.md` | Auto-generated write-up: protocol, sanity checks, answers to RQ1 and RQ2, which activity breaks first, and a check of each expectation in the proposal. |
| `tables/summary.csv` | One row per classifier × reduction: scores, confidence intervals, change from the full-feature model, test p-values, times and best hyperparameters. |
| `tables/per_class_f1.csv`, `knees.csv`, `per_subject_macro_f1.csv`, `confusion_matrices.csv` | Per-activity scores, knees, per-subject scores and confusion counts. |
| `tables/cv_folds.csv`, `cv_grid.csv` | Per-fold cross-validation scores and the full grid-search results. |
| `figures/` | Macro-F1 vs. k curves (full and zoomed), per-activity F1 vs. k, a heatmap of per-activity changes, confusion matrices, PCA explained variance, 2-D PCA and LDA projections, cost vs. k, and cross-validation vs. test scores. |
| `runs/` | Saved per-configuration results and test predictions, used for resuming and for `--analyze-only`. |

## Repository layout

```
data/processed/        cleaned train/test CSVs, feature names, list of duplicate columns
scripts/
  main.py              entry point: training, tuning, evaluation, then the outputs
  config.py            reductions, classifiers, hyperparameter grids, pipeline builder
  evaluation.py        metrics, bootstrap, Wilcoxon + Holm, knee rule
  analysis.py          builds the result tables from saved runs
  plots.py             all figures
  report.py            writes report.md
  load_har.py          loads the cleaned data (features, labels, subject ids)
  build_csv.py         rebuilds data/processed/ from the raw UCI download
requirements.txt       pinned package versions
```

## Rebuilding the data (optional)

`data/processed/` is committed, so this step is needed only to regenerate it from scratch. Download the UCI HAR dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and unzip it so that `data/raw/UCI HAR Dataset/` exists. Then run:

```bash
python scripts/build_csv.py
```

The script converts the raw text files to CSV and prints integrity checks: subject overlap, missing values, duplicate columns and class balance.
