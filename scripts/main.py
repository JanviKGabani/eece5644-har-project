"""Dimensionality reduction for UCI HAR: run the full study from the proposal.

    python scripts/main.py                  # full study -> results/
    python scripts/main.py --quick          # smoke test, small grids -> results_quick/
    python scripts/main.py --classifiers logreg linsvm --reductions none pca_50 lda
    python scripts/main.py --analyze-only   # rebuild tables/figures/report from cached runs

For every classifier x reduction cell:
  GridSearchCV over a StandardScaler -> reducer -> classifier pipeline,
  GroupKFold(5) by subject on the 21 training subjects, scored by macro-F1;
  the refit model then predicts the 9 test subjects once.
Each cell is cached in <out>/runs/, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import os
import sys
import time
import warnings

# Silence library warnings (collinearity, convergence) in the parallel CV workers.
# Warnings raised by the final refit run in this process and are kept in each run's JSON.
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import plots  # noqa: E402
from analysis import analyze, load_runs, pca_variance_table  # noqa: E402
from config import (CLASSIFIER_LABELS, N_BOOT, N_FOLDS, ROOT, SEED, build_pipeline,  # noqa: E402
                    classifier_grids, reduction_names)
from evaluation import confusion, scores  # noqa: E402
from load_har import ACTIVITY_ORDER, load_har  # noqa: E402
from report import write_report  # noqa: E402


def _jsonable(v):
    if isinstance(v, tuple):
        return list(v)
    if isinstance(v, np.generic):
        return v.item()
    return v


def load_data():
    Xtr, ytr, gtr, Xte, yte, gte = load_har()
    code = {a: i for i, a in enumerate(ACTIVITY_ORDER)}
    return {"X_train": Xtr.to_numpy(np.float64), "y_train": ytr.map(code).to_numpy(np.int64),
            "g_train": gtr.to_numpy(), "X_test": Xte.to_numpy(np.float64),
            "y_test": yte.map(code).to_numpy(np.int64), "g_test": gte.to_numpy(),
            "feature_names": list(Xtr.columns)}


def sanity_checks(d):
    lines = []
    tr, te = set(d["g_train"]), set(d["g_test"])
    assert not tr & te, "train and test subjects overlap"
    lines.append(f"Train subjects ({len(tr)}) and test subjects ({len(te)}) are disjoint.")
    for i, (a, b) in enumerate(GroupKFold(N_FOLDS).split(d["X_train"], d["y_train"], d["g_train"])):
        assert not set(d["g_train"][a]) & set(d["g_train"][b]), f"fold {i} shares a subject"
    lines.append(f"All {N_FOLDS} GroupKFold folds hold out subjects never seen in their training part.")
    assert np.isfinite(d["X_train"]).all() and np.isfinite(d["X_test"]).all()
    lines.append("No missing or non-finite feature values.")
    return lines


def run_cell(clf, red, d, out_runs, args):
    path = out_runs / f"{clf}__{red}.json"
    if path.exists() and not args.force:
        return "cached"
    pipe, grid = build_pipeline(red, clf, quick=args.quick)
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=GroupKFold(N_FOLDS),
                      n_jobs=args.n_jobs, refit=True, error_score="raise")
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gs.fit(d["X_train"], d["y_train"], groups=d["g_train"])
    grid_time = time.perf_counter() - t0
    predict_time = np.inf   # best of 3: the least noisy estimate of inference cost
    for _ in range(3):
        t0 = time.perf_counter()
        y_pred = gs.predict(d["X_test"])
        predict_time = min(predict_time, time.perf_counter() - t0)

    best = gs.best_estimator_
    steps = best.named_steps
    if "lda" in steps:
        dims = int(steps["lda"].n_components)   # C - 1 = 5 discriminant directions
    elif "pca" in steps:
        dims = int(steps["pca"].n_components_)
    else:
        dims = d["X_train"].shape[1]
    i = gs.best_index_
    cv = gs.cv_results_
    meta = {
        "classifier": clf, "reduction": red, "dims": dims,
        "pca_k_before_lda": int(steps["pca"].n_components_) if ("pca" in steps and "lda" in steps) else None,
        "best_params": {k: _jsonable(v) for k, v in gs.best_params_.items()},
        "cv_mean": float(cv["mean_test_score"][i]), "cv_std": float(cv["std_test_score"][i]),
        "cv_folds": [float(cv[f"split{f}_test_score"][i]) for f in range(N_FOLDS)],
        "cv_grid": [{"params": json.dumps({k: _jsonable(v) for k, v in p.items()}),
                     "mean_macro_f1": 100 * float(m), "std_macro_f1": 100 * float(s),
                     "mean_fit_time_s": float(ft), "rank": int(rk)}
                    for p, m, s, ft, rk in zip(cv["params"], cv["mean_test_score"], cv["std_test_score"],
                                               cv["mean_fit_time"], cv["rank_test_score"])],
        "refit_time": float(gs.refit_time_), "grid_time": grid_time, "predict_time": predict_time,
        "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught}),
    }
    np.savez_compressed(path.with_suffix(".npz"), y_pred=y_pred.astype(np.int8))
    path.write_text(json.dumps(meta, indent=1))
    sc = scores(d["y_test"], y_pred)
    return (f"dims={dims:>3}  CV {100 * meta['cv_mean']:.2f}  test macro-F1 {sc['macro_f1']:.2f}  "
            f"acc {sc['accuracy']:.2f}  ({grid_time:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small grids and sweep; writes to results_quick/")
    ap.add_argument("--classifiers", nargs="+", default=None, help=f"subset of {list(CLASSIFIER_LABELS)}")
    ap.add_argument("--reductions", nargs="+", default=None, help="subset of reduction names")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-run cells that are already cached")
    ap.add_argument("--analyze-only", action="store_true", help="skip training; use cached runs")
    ap.add_argument("--out", default=None, help="output folder (default results/ or results_quick/)")
    args = ap.parse_args()

    out = ROOT / (args.out or ("results_quick" if args.quick else "results"))
    runs_dir, tab_dir, fig_dir = out / "runs", out / "tables", out / "figures"
    for p in (runs_dir, tab_dir, fig_dir):
        p.mkdir(parents=True, exist_ok=True)

    classifiers = args.classifiers or list(classifier_grids(args.quick))
    reductions = args.reductions or reduction_names(args.quick)
    if "none" not in reductions:
        reductions = ["none"] + reductions   # every comparison is against the full-feature model
    n_boot = args.n_boot or (300 if args.quick else N_BOOT)

    d = load_data()
    sanity = sanity_checks(d)
    print("\n".join(sanity))

    # ---------- train / tune / predict ----------
    if not args.analyze_only:
        total = len(classifiers) * len(reductions)
        t_start = time.perf_counter()
        n = 0
        for clf in classifiers:
            for red in reductions:
                n += 1
                msg = run_cell(clf, red, d, runs_dir, args)
                print(f"[{n:>3}/{total}] {clf:<7} {red:<11} {msg}   "
                      f"(elapsed {(time.perf_counter() - t_start) / 60:.1f} min)", flush=True)

    # ---------- statistics and tables ----------
    runs = load_runs(runs_dir, classifiers, reductions)
    if not runs:
        sys.exit("no cached runs found")
    tables = analyze(runs, d["y_test"], d["g_test"], n_boot, SEED)
    pca_full = make_pipeline(StandardScaler(), PCA(svd_solver="full")).fit(d["X_train"])
    tables["pca_explained_variance"] = pca_variance_table(pca_full[-1])
    for name, df in tables.items():
        df.to_csv(tab_dir / f"{name}.csv", index=False, float_format="%.4f")
    (tab_dir / "sanity_checks.txt").write_text("\n".join(sanity) + "\n")

    # ---------- figures ----------
    s, pc, kn = tables["summary"], tables["per_class_f1"], tables["knees"]
    figs = []

    def fig(name, caption, fn, *a, **k):
        fn(*a, **k)
        figs.append((name, caption))

    fig("macro_f1_vs_k.png", "Macro-F1 vs. number of principal components", plots.macro_f1_vs_k,
        s, kn, fig_dir / "macro_f1_vs_k.png")
    fig("macro_f1_vs_k_zoom.png", "Macro-F1 vs. k, zoomed near the full-feature score",
        plots.macro_f1_vs_k, s, kn, fig_dir / "macro_f1_vs_k_zoom.png", zoom=True)
    fig("per_class_f1_vs_k.png", "Per-activity F1 vs. k", plots.per_class_f1_vs_k, pc,
        fig_dir / "per_class_f1_vs_k.png")
    fig("per_class_delta_heatmap.png", "Per-activity F1 change from the full-feature model",
        plots.per_class_delta_heatmap, pc, s, fig_dir / "per_class_delta_heatmap.png")

    for clf in dict.fromkeys(s.classifier):
        cells, titles = [], []
        knee = kn[(kn.classifier == clf) & (kn.scope == "macro_f1")].knee_k if not kn.empty else []
        picks = ["none"]
        if len(knee) and not knee.isna().iloc[0] and f"pca_{int(knee.iloc[0])}" in reductions:
            picks.append(f"pca_{int(knee.iloc[0])}")
        picks.append("lda")
        for red in picks:
            if (clf, red) in runs:
                row = s[(s.classifier == clf) & (s.reduction == red)].iloc[0]
                cells.append(confusion(d["y_test"], runs[(clf, red)]["y_pred"]))
                tag = " (knee)" if red.startswith("pca_") else ""
                titles.append(f"{row.label}{tag}: macro-F1 {row.test_macro_f1:.1f}")
        name = f"confusion_{clf}.png"
        fig(name, f"Confusion matrices, {CLASSIFIER_LABELS[clf]}", plots.confusion_panels, cells, titles,
            fig_dir / name, CLASSIFIER_LABELS[clf])

    fig("pca_variance.png", "PCA explained variance", plots.pca_variance,
        tables["pca_explained_variance"], fig_dir / "pca_variance.png")
    Zp = make_pipeline(StandardScaler(), PCA(n_components=2, svd_solver="full")).fit(d["X_train"])
    ev = Zp[-1].explained_variance_ratio_
    fig("projection_pca2d.png", "Test windows on the first two principal components", plots.projection_2d,
        Zp.transform(d["X_test"]), d["y_test"], fig_dir / "projection_pca2d.png",
        "Test windows, first two principal components (fit on training subjects)",
        f"PC 1 ({ev[0]:.1%} of variance)", f"PC 2 ({ev[1]:.1%} of variance)")
    Zl = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=5)).fit(d["X_train"], d["y_train"])
    er = Zl[-1].explained_variance_ratio_
    fig("projection_lda2d.png", "Test windows on the first two LDA directions", plots.projection_2d,
        Zl.transform(d["X_test"]), d["y_test"], fig_dir / "projection_lda2d.png",
        "Test windows, first two LDA directions (fit on training subjects)",
        f"LD 1 ({er[0]:.1%} of between-class variance)", f"LD 2 ({er[1]:.1%})")
    fig("time_vs_k.png", "Training and inference cost vs. k", plots.time_vs_k, s, fig_dir / "time_vs_k.png")
    fig("cv_vs_test.png", "CV estimate vs. held-out test score", plots.cv_vs_test, s, fig_dir / "cv_vs_test.png")

    # ---------- report ----------
    info = {"quick": args.quick, "n_boot": n_boot, "sanity": sanity, "figures": figs,
            "n_train": len(d["y_train"]), "n_test": len(d["y_test"]),
            "n_train_subj": len(set(d["g_train"])), "n_test_subj": len(set(d["g_test"])),
            "n_features": d["X_train"].shape[1]}
    write_report(out / "report.md", tables, info)
    print(f"\nWrote tables to {tab_dir}\nWrote figures to {fig_dir}\nWrote report to {out / 'report.md'}")


if __name__ == "__main__":
    main()
