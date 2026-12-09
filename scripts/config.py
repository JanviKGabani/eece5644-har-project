"""Experiment settings: the reductions, classifiers and grids from the proposal.

Every model is one sklearn Pipeline  StandardScaler -> reducer -> classifier,
so the scaler, PCA and LDA are re-fit on the training part of every split
(CV folds and the final refit) and never see held-out subjects.
"""
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]

SEED = 0
N_FOLDS = 5                 # GroupKFold by subject on the 21 training subjects
N_BOOT = 2000               # bootstrap resamples of the test windows
DEGRADE_PTS = 1.0           # "degrades" = macro-F1 drop of more than 1 point ...
                            # ... whose paired 95% CI also lies entirely below 0
N_CLASSES = 6
LDA_DIMS = N_CLASSES - 1    # C - 1

PCA_KS = [2, 5, 10, 20, 50, 100, 150, 200, 300, 561]
VAR_TARGETS = [0.90, 0.95, 0.99]
PCA_LDA_KS = [20, 50, 100, 200]   # PCA size before LDA, tuned by CV

CLASSIFIER_LABELS = {
    "logreg": "Logistic regression (L2)",
    "linsvm": "Linear SVM",
    "rbfsvm": "RBF SVM",
    "mlp": "MLP",
}


def classifier_grids(quick: bool = False):
    """name -> (estimator, param grid). Param keys are relative to the 'clf' step."""
    if quick:
        return {
            "logreg": (LogisticRegression(max_iter=3000), {"C": [1.0]}),
            "linsvm": (LinearSVC(max_iter=10000, random_state=SEED), {"C": [0.01]}),
            "rbfsvm": (SVC(kernel="rbf"), {"C": [10.0], "gamma": ["scale"]}),
            "mlp": (MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED),
                    {"hidden_layer_sizes": [(100,)], "alpha": [1e-4]}),
        }
    return {
        "logreg": (LogisticRegression(max_iter=3000), {"C": [0.01, 0.1, 1.0, 10.0]}),
        "linsvm": (LinearSVC(max_iter=10000, random_state=SEED),
                   {"C": [0.001, 0.01, 0.1, 1.0]}),
        "rbfsvm": (SVC(kernel="rbf"),
                   {"C": [1.0, 10.0, 100.0], "gamma": ["scale", 1e-3, 1e-2]}),
        "mlp": (MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED),
                {"hidden_layer_sizes": [(100,), (128, 64)], "alpha": [1e-4, 1e-2]}),
    }


def reduction_names(quick: bool = False):
    ks = [2, 10, 50, 561] if quick else PCA_KS
    vts = [0.95] if quick else VAR_TARGETS
    return (["none"] + [f"pca_{k}" for k in ks]
            + [f"pca_var{round(v * 100)}" for v in vts]
            + ["lda", "lda_shrink", "pca_lda"])


def reduction_steps(name: str, quick: bool = False):
    """Return (list of pipeline steps between scaler and classifier, extra grid)."""
    if name == "none":
        return [], {}
    if name.startswith("pca_var"):
        frac = int(name.removeprefix("pca_var")) / 100
        return [("pca", PCA(n_components=frac, svd_solver="full"))], {}
    if name.startswith("pca_") and name[4:].isdigit():
        return [("pca", PCA(n_components=int(name[4:]), svd_solver="full"))], {}
    if name == "lda":
        return [("lda", LinearDiscriminantAnalysis(n_components=LDA_DIMS, solver="svd"))], {}
    if name == "lda_shrink":
        return [("lda", LinearDiscriminantAnalysis(n_components=LDA_DIMS, solver="eigen",
                                                   shrinkage="auto"))], {}
    if name == "pca_lda":
        ks = [50] if quick else PCA_LDA_KS
        return ([("pca", PCA(svd_solver="full")),
                 ("lda", LinearDiscriminantAnalysis(n_components=LDA_DIMS, solver="svd"))],
                {"pca__n_components": ks})
    raise ValueError(f"unknown reduction {name!r}")


def build_pipeline(reduction: str, clf_name: str, quick: bool = False):
    """Pipeline and GridSearchCV param grid for one (reduction, classifier) cell."""
    est, clf_grid = classifier_grids(quick)[clf_name]
    steps, red_grid = reduction_steps(reduction, quick)
    pipe = Pipeline([("scale", StandardScaler()), *steps, ("clf", est)])
    grid = {**red_grid, **{f"clf__{k}": v for k, v in clf_grid.items()}}
    return pipe, grid


def pca_sweep_k(reduction: str):
    """k for a fixed-k PCA reduction, else None."""
    if reduction.startswith("pca_") and reduction[4:].isdigit():
        return int(reduction[4:])
    return None


def reduction_label(reduction: str) -> str:
    if reduction == "none":
        return "None (561)"
    if reduction.startswith("pca_var"):
        return f"PCA {reduction.removeprefix('pca_var')}% var"
    if pca_sweep_k(reduction) is not None:
        return f"PCA-{pca_sweep_k(reduction)}"
    return {"lda": "LDA (5)", "lda_shrink": "Shrinkage LDA (5)", "pca_lda": "PCA+LDA (5)"}[reduction]
