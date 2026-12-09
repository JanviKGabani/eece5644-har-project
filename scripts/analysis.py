"""Turn cached test predictions into the result tables.

Everything here reads results/runs/*.json|npz, so the statistics can be
recomputed (or changed) without re-training any model.
"""
import json

import numpy as np
import pandas as pd

from config import CLASSIFIER_LABELS, pca_sweep_k, reduction_label
from evaluation import (bootstrap_indices, bootstrap_stats, ci, find_knee, holm,
                        is_degraded, per_subject_macro_f1, scores, wilcoxon_p)
from load_har import ACTIVITY_ORDER


def load_runs(runs_dir, classifiers, reductions):
    runs = {}
    for clf in classifiers:
        for red in reductions:
            p = runs_dir / f"{clf}__{red}.json"
            if p.exists():
                meta = json.loads(p.read_text())
                meta["y_pred"] = np.load(p.with_suffix(".npz"))["y_pred"]
                runs[(clf, red)] = meta
    return runs


def _verdict(delta, lo, hi, degraded):
    if degraded:
        return "degraded"
    if lo > 0:
        return "better"
    return "no meaningful change"


def analyze(runs, y, subjects, n_boot, seed):
    """Return a dict of DataFrames (summary, per_class, per_subject, knees, cv_folds,
    cv_grid, confusion)."""
    idx = bootstrap_indices(len(y), n_boot, seed)
    point = {k: scores(y, r["y_pred"]) for k, r in runs.items()}
    boot = {k: bootstrap_stats(y, r["y_pred"], idx) for k, r in runs.items()}
    subj = {k: per_subject_macro_f1(y, r["y_pred"], subjects) for k, r in runs.items()}

    classifiers = list(dict.fromkeys(c for c, _ in runs))
    rows, pc_rows, subj_rows, cm_rows, fold_rows, grid_rows = [], [], [], [], [], []
    for clf in classifiers:
        full = (clf, "none")
        has_full = full in runs
        clf_rows = []
        for (c, red), r in runs.items():
            if c != clf:
                continue
            key = (c, red)
            p, b = point[key], boot[key]
            lo, hi = ci(b["macro_f1"])
            alo, ahi = ci(b["accuracy"])
            row = {
                "classifier": clf, "reduction": red, "label": reduction_label(red),
                "sweep_k": pca_sweep_k(red), "dims": r["dims"],
                "pca_k_before_lda": r.get("pca_k_before_lda"),
                "cv_macro_f1": 100 * r["cv_mean"], "cv_std": 100 * r["cv_std"],
                "test_macro_f1": p["macro_f1"], "macro_f1_ci_lo": lo, "macro_f1_ci_hi": hi,
                "accuracy": p["accuracy"], "accuracy_ci_lo": alo, "accuracy_ci_hi": ahi,
                "fit_time_s": r["refit_time"], "grid_search_time_s": r["grid_time"],
                "predict_time_s": r["predict_time"],
                "predict_us_per_window": 1e6 * r["predict_time"] / len(y),
                "best_params": json.dumps(r["best_params"]),
                "n_warnings_refit": len(r.get("warnings", [])),
            }
            if has_full:
                d = p["macro_f1"] - point[full]["macro_f1"]
                dlo, dhi = ci(b["macro_f1"] - boot[full]["macro_f1"])
                deg = is_degraded(d, dhi) if red != "none" else False
                row.update(delta_vs_full=d, delta_ci_lo=dlo, delta_ci_hi=dhi, degraded=deg,
                           verdict="reference" if red == "none" else _verdict(d, dlo, dhi, deg))
                row["wilcoxon_p"] = (np.nan if red == "none" else
                                     wilcoxon_p(list(subj[key].values()), list(subj[full].values())))
            clf_rows.append(row)

            pc_lo, pc_hi = ci(b["per_class_f1"])
            for ci_, act in enumerate(ACTIVITY_ORDER):
                pr = {"classifier": clf, "reduction": red, "label": reduction_label(red),
                      "sweep_k": pca_sweep_k(red), "dims": r["dims"], "activity": act,
                      "f1": p["per_class_f1"][ci_], "f1_ci_lo": pc_lo[ci_], "f1_ci_hi": pc_hi[ci_]}
                if has_full:
                    dd = p["per_class_f1"][ci_] - point[full]["per_class_f1"][ci_]
                    dlo, dhi = ci(b["per_class_f1"][:, ci_] - boot[full]["per_class_f1"][:, ci_])
                    pr.update(delta_vs_full=dd, delta_ci_lo=dlo, delta_ci_hi=dhi,
                              degraded=is_degraded(dd, dhi) if red != "none" else False)
                pc_rows.append(pr)

            for s, v in subj[key].items():
                subj_rows.append({"classifier": clf, "reduction": red, "subject": s, "macro_f1": v})
            cm = p["confusion"]
            for t, at in enumerate(ACTIVITY_ORDER):
                for q, ap in enumerate(ACTIVITY_ORDER):
                    cm_rows.append({"classifier": clf, "reduction": red, "true": at,
                                    "pred": ap, "count": int(cm[t, q])})
            for f, s in enumerate(r["cv_folds"]):
                fold_rows.append({"classifier": clf, "reduction": red, "fold": f, "macro_f1": 100 * s})
            for g in r["cv_grid"]:
                grid_rows.append({"classifier": clf, "reduction": red, **g})

        if has_full:
            tested = [i for i, rw in enumerate(clf_rows) if rw["reduction"] != "none"]
            adj = holm([clf_rows[i]["wilcoxon_p"] for i in tested]) if tested else []
            for i, a in zip(tested, adj):
                clf_rows[i]["wilcoxon_p_holm"] = a
        rows += clf_rows

    summary = pd.DataFrame(rows)
    per_class = pd.DataFrame(pc_rows)
    knees = compute_knees(summary, per_class)
    return {"summary": summary, "per_class_f1": per_class,
            "per_subject_macro_f1": pd.DataFrame(subj_rows), "knees": knees,
            "cv_folds": pd.DataFrame(fold_rows), "cv_grid": pd.DataFrame(grid_rows),
            "confusion_matrices": pd.DataFrame(cm_rows)}


def compute_knees(summary, per_class):
    """RQ2: smallest PCA k that does not degrade, overall and per activity."""
    rows = []
    if "degraded" not in summary:
        return pd.DataFrame(rows)
    for clf, g in summary.groupby("classifier", sort=False):
        sw = g[g.sweep_k.notna()].sort_values("sweep_k")
        full = g[g.reduction == "none"]
        if sw.empty or full.empty:
            continue
        knee = find_knee(sw.sweep_k.astype(int).tolist(), sw.degraded.tolist())
        at = sw[sw.sweep_k == knee].iloc[0] if knee is not None else None
        rows.append({"classifier": clf, "classifier_label": CLASSIFIER_LABELS.get(clf, clf),
                     "scope": "macro_f1", "knee_k": knee,
                     "score_at_knee": at.test_macro_f1 if at is not None else np.nan,
                     "delta_at_knee": at.delta_vs_full if at is not None else np.nan,
                     "delta_ci_lo_at_knee": at.delta_ci_lo if at is not None else np.nan,
                     "delta_ci_hi_at_knee": at.delta_ci_hi if at is not None else np.nan,
                     "full_score": full.test_macro_f1.iloc[0]})
        pc = per_class[(per_class.classifier == clf)]
        for act, h in pc.groupby("activity", sort=False):
            hs = h[h.sweep_k.notna()].sort_values("sweep_k")
            k = find_knee(hs.sweep_k.astype(int).tolist(), hs.degraded.tolist())
            a = hs[hs.sweep_k == k].iloc[0] if k is not None else None
            # Tie-break for "breaks first": the F1 change one sweep step below the knee.
            below = hs[hs.sweep_k < k] if k is not None else hs.iloc[0:0]
            rows.append({"classifier": clf, "classifier_label": CLASSIFIER_LABELS.get(clf, clf),
                         "scope": act, "knee_k": k,
                         "score_at_knee": a.f1 if a is not None else np.nan,
                         "delta_at_knee": a.delta_vs_full if a is not None else np.nan,
                         "delta_ci_lo_at_knee": a.delta_ci_lo if a is not None else np.nan,
                         "delta_ci_hi_at_knee": a.delta_ci_hi if a is not None else np.nan,
                         "delta_below_knee": below.delta_vs_full.iloc[-1] if not below.empty else np.nan,
                         "full_score": h[h.reduction == "none"].f1.iloc[0]})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["knee_k"] = out["knee_k"].astype("Int64")
    return out


def pca_variance_table(X_train_scaled_pca):
    ev = X_train_scaled_pca.explained_variance_ratio_
    return pd.DataFrame({"component": np.arange(1, len(ev) + 1), "explained_variance_ratio": ev,
                         "cumulative": np.cumsum(ev)})
