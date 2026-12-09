"""Metrics, bootstrap confidence intervals, paired tests and the RQ2 knee rule.

Labels are integers 0..C-1 in ACTIVITY_ORDER. Scores are reported in points
(macro-F1 x 100) so "a drop of 1 point" reads directly off the tables.
"""
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from config import DEGRADE_PTS, N_CLASSES


# ---------- point metrics ----------
def confusion(y, yhat, c=N_CLASSES):
    return np.bincount(y * c + yhat, minlength=c * c).reshape(c, c)


def _f1_from_confusion(cm):
    """cm[..., true, pred] -> per-class F1 along the last axis (0 where undefined)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    fp = cm.sum(axis=-2) - tp
    fn = cm.sum(axis=-1) - tp
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)


def scores(y, yhat):
    cm = confusion(y, yhat)
    f1 = _f1_from_confusion(cm)
    return {"accuracy": 100 * np.trace(cm) / cm.sum(), "macro_f1": 100 * f1.mean(),
            "per_class_f1": 100 * f1, "confusion": cm}


# ---------- bootstrap ----------
def bootstrap_indices(n, n_boot, seed):
    """One shared index matrix: every model is resampled on the SAME windows,
    so differences between models are paired bootstrap differences."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n), dtype=np.int32)


def bootstrap_stats(y, yhat, idx, c=N_CLASSES):
    """Per-resample accuracy, macro-F1 and per-class F1 (points). Shapes (B,), (B,), (B, C)."""
    b = idx.shape[0]
    codes = (y * c + yhat)[idx] + (np.arange(b) * c * c)[:, None]
    cm = np.bincount(codes.ravel(), minlength=b * c * c).reshape(b, c, c)
    f1 = 100 * _f1_from_confusion(cm)
    acc = 100 * np.trace(cm, axis1=1, axis2=2) / idx.shape[1]
    return {"accuracy": acc, "macro_f1": f1.mean(axis=1), "per_class_f1": f1}


def ci(samples, level=0.95, axis=0):
    a = (1 - level) / 2
    return np.percentile(samples, [100 * a, 100 * (1 - a)], axis=axis)


# ---------- per-subject paired test (Demsar, 2006: subjects as the paired units) ----------
def per_subject_macro_f1(y, yhat, subjects):
    out = {}
    for s in np.unique(subjects):
        m = subjects == s
        out[int(s)] = 100 * f1_score(y[m], yhat[m], average="macro",
                                     labels=list(range(N_CLASSES)), zero_division=0)
    return out


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p over paired per-subject scores; 1.0 if identical."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------- RQ2 knee ----------
def is_degraded(delta, delta_ci_hi, tol=DEGRADE_PTS):
    """A drop of more than `tol` points that the paired 95% CI confirms (upper bound < 0)."""
    return bool(delta < -tol and delta_ci_hi < 0)


def find_knee(ks, degraded):
    """Smallest k such that it and every larger k in the sweep are not degraded.

    Requiring all larger k to pass guards against a lucky small k sitting below
    a degraded one. Returns None if even the largest k degrades.
    """
    order = np.argsort(ks)
    ks, degraded = np.asarray(ks)[order], np.asarray(degraded)[order]
    knee = None
    for k, d in zip(ks[::-1], degraded[::-1]):
        if d:
            break
        knee = int(k)
    return knee
