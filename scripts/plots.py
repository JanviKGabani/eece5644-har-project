"""All figures. Static PNGs (matplotlib, Agg).

Colour roles (reference palette, fixed slot order, never cycled):
activities take categorical slots 1-6 and also get a distinct marker, so
identity never relies on colour alone; magnitude uses one blue ramp;
signed differences use a red <-> gray <-> blue diverging ramp.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from config import CLASSIFIER_LABELS, VAR_TARGETS  # noqa: E402
from load_har import ACTIVITY_ORDER  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ACT_COLOR = dict(zip(ACTIVITY_ORDER, SERIES))
ACT_MARKER = dict(zip(ACTIVITY_ORDER, ["o", "s", "^", "D", "v", "P"]))
ACT_SHORT = {"WALKING": "Walking", "WALKING_UPSTAIRS": "Upstairs", "WALKING_DOWNSTAIRS": "Downstairs",
             "SITTING": "Sitting", "STANDING": "Standing", "LAYING": "Lying"}
STATIC = {"SITTING", "STANDING"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#a3191a", "#ec4647", "#f4a5a5", "#efefef", "#9dc8f7", "#257de0", "#0f4a96"])
LDA_STYLE = {"lda": ("o", "LDA (5-D)"), "lda_shrink": ("s", "Shrinkage LDA (5-D)"),
             "pca_lda": ("^", "PCA+LDA (5-D)")}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 5,
})


def _log_k_axis(ax, ks):
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


# ---------- RQ2: macro-F1 vs number of components ----------
def macro_f1_vs_k(summary, knees, out, zoom=False):
    clfs = list(dict.fromkeys(summary.classifier))
    n = len(clfs)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), squeeze=False)
    for ax, clf in zip(axes.ravel(), clfs):
        g = summary[summary.classifier == clf]
        sw = g[g.sweep_k.notna()].sort_values("sweep_k")
        full = g[g.reduction == "none"]
        ks = sw.sweep_k.astype(int).tolist()
        if not full.empty:
            f = full.iloc[0]
            ax.axhspan(f.macro_f1_ci_lo, f.macro_f1_ci_hi, color=NEUTRAL, alpha=0.18, lw=0)
            ax.axhline(f.test_macro_f1, color=TEXT2, ls="--", lw=1.2, label="All 561 features")
            ax.axhline(f.test_macro_f1 - 1, color=TEXT2, ls=":", lw=1, label="Full − 1 point")
        ax.fill_between(ks, sw.macro_f1_ci_lo, sw.macro_f1_ci_hi, color=SERIES[0], alpha=0.18, lw=0)
        ax.plot(ks, sw.test_macro_f1, "-o", color=SERIES[0], label="PCA-k (95% CI band)",
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        var = g[g.reduction.str.startswith("pca_var")]
        if not var.empty:
            ax.plot(var.dims, var.test_macro_f1, "D", color=SERIES[2], ms=6, markeredgecolor="white",
                    label="PCA by explained variance", zorder=4)
            for _, v in var.iterrows():
                ax.annotate(v.reduction.removeprefix("pca_var") + "%", (v.dims, v.test_macro_f1),
                            textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7,
                            color=TEXT2)
        for j, (red, (mk, lab)) in enumerate(LDA_STYLE.items()):
            r = g[g.reduction == red]
            if not r.empty:
                x = 5 * (0.8, 1.0, 1.25)[j]
                r = r.iloc[0]
                ax.errorbar(x, r.test_macro_f1,
                            yerr=[[r.test_macro_f1 - r.macro_f1_ci_lo], [r.macro_f1_ci_hi - r.test_macro_f1]],
                            fmt=mk, color=SERIES[1], ms=6, mec="white", capsize=2, lw=1, label=lab,
                            zorder=4)
        kn = knees[(knees.classifier == clf) & (knees.scope == "macro_f1")] if not knees.empty else knees
        if not kn.empty and not kn.knee_k.isna().iloc[0]:
            k = int(kn.knee_k.iloc[0])
            ax.axvline(k, color=TEXT, lw=1, ls="-.", alpha=0.7)
            ax.annotate(f"knee k={k}", (k, 0.02), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", fontsize=8)
        _log_k_axis(ax, ks)
        ax.set_title(CLASSIFIER_LABELS.get(clf, clf))
        ax.set_xlabel("Number of principal components k (log scale)")
        ax.set_ylabel("Test macro-F1 (points)")
        if zoom and not full.empty:
            f = full.iloc[0].test_macro_f1
            ax.set_ylim(f - 6, min(100.5, f + 3))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Test macro-F1 vs. PCA dimension" + (" (zoomed near the full-feature score)" if zoom else ""),
                 y=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    _save(fig, out)


def per_class_f1_vs_k(per_class, out):
    clfs = list(dict.fromkeys(per_class.classifier))
    n = len(clfs)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), squeeze=False)
    for ax, clf in zip(axes.ravel(), clfs):
        g = per_class[(per_class.classifier == clf) & per_class.sweep_k.notna()]
        ks = sorted(g.sweep_k.astype(int).unique())
        for act in ACTIVITY_ORDER:
            h = g[g.activity == act].sort_values("sweep_k")
            ax.plot(h.sweep_k, h.f1, "-", marker=ACT_MARKER[act], color=ACT_COLOR[act],
                    lw=2.2 if act in STATIC else 1.3, mec="white", mew=0.7, label=ACT_SHORT[act])
        _log_k_axis(ax, ks)
        ax.set_title(CLASSIFIER_LABELS.get(clf, clf))
        ax.set_xlabel("Number of principal components k (log scale)")
        ax.set_ylabel("Test F1 (points)")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Per-activity test F1 vs. PCA dimension (sitting and standing drawn thicker)", y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    _save(fig, out)


def per_class_delta_heatmap(per_class, summary, out):
    clfs = list(dict.fromkeys(per_class.classifier))
    order = (summary[summary.classifier == clfs[0]]
             .assign(o=lambda d: d.dims.where(d.sweep_k.notna(), 10_000 + d.index))
             .sort_values("o").reduction.tolist())
    order = [r for r in order if r != "none"]
    labels = [summary[summary.reduction == r].label.iloc[0] for r in order]
    fig, axes = plt.subplots(len(clfs), 1, figsize=(1.6 + 0.62 * len(order), 0.6 + 2.0 * len(clfs)),
                             squeeze=False, sharex=True, gridspec_kw={"hspace": 0.28})
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=10)
    for ax, clf in zip(axes[:, 0], clfs):
        g = per_class[per_class.classifier == clf]
        M = np.full((len(ACTIVITY_ORDER), len(order)), np.nan)
        for j, red in enumerate(order):
            for i, act in enumerate(ACTIVITY_ORDER):
                v = g[(g.reduction == red) & (g.activity == act)]
                if not v.empty:
                    M[i, j] = v.delta_vs_full.iloc[0]
        im = ax.imshow(np.clip(M, -10, 10), cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(M[i, j]) > 6 else TEXT)
        ax.set_yticks(range(len(ACTIVITY_ORDER)), [ACT_SHORT[a] for a in ACTIVITY_ORDER])
        ax.set_xticks(range(len(order)), labels, rotation=45, ha="right")
        ax.tick_params(axis="x", labelbottom=ax is axes[-1, 0])
        ax.set_title(CLASSIFIER_LABELS.get(clf, clf), loc="left")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes[:, 0], shrink=0.6, pad=0.01)
    cb.set_label("F1 change vs. all 561 features (points, clipped at ±10)")
    fig.suptitle("Per-activity F1 change from the full-feature model", x=0.45)
    _save(fig, out)


# ---------- confusion matrices ----------
def confusion_panels(cms, titles, out, suptitle):
    fig, axes = plt.subplots(1, len(cms), figsize=(3.4 * len(cms), 3.4), squeeze=False)
    names = [ACT_SHORT[a] for a in ACTIVITY_ORDER]
    for ax, cm, t in zip(axes[0], cms, titles):
        P = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(P, cmap=BLUES, vmin=0, vmax=100)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                if P[i, j] >= 0.5:
                    ax.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if P[i, j] > 55 else TEXT)
        ax.set_xticks(range(6), names, rotation=45, ha="right")
        ax.set_yticks(range(6), names if ax is axes[0, 0] else [""] * 6)
        ax.set_xlabel("Predicted")
        if ax is axes[0, 0]:
            ax.set_ylabel("True")
        ax.set_title(t, fontsize=9)
        ax.grid(False)
    fig.suptitle(suptitle + "  (row-normalised %, test subjects)")
    fig.tight_layout()
    _save(fig, out)


# ---------- PCA variance and 2-D projections ----------
def pca_variance(vt, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    m = min(100, len(vt))
    a.plot(vt.component[:m], 100 * vt.explained_variance_ratio[:m], "-", color=SERIES[0])
    a.set_yscale("log")
    a.set_xlabel("Principal component")
    a.set_ylabel("Explained variance (%), log scale")
    a.set_title("Scree plot (first 100 components)")
    b.plot(vt.component, 100 * vt.cumulative, "-", color=SERIES[0])
    b.set_xscale("log")
    for t in VAR_TARGETS:
        k = int(np.searchsorted(vt.cumulative.to_numpy(), t) + 1)
        b.axhline(100 * t, color=TEXT2, ls=":", lw=1)
        b.plot(k, 100 * t, "o", color=SERIES[0], mec="white")
        b.annotate(f"{t:.0%} at k={k}", (k, 100 * t), textcoords="offset points", xytext=(6, -10),
                   fontsize=8)
    b.set_xlabel("Number of components k (log scale)")
    b.set_ylabel("Cumulative explained variance (%)")
    b.set_title("Cumulative explained variance")
    fig.suptitle("PCA on standardised training windows (21 subjects)")
    fig.tight_layout()
    _save(fig, out)


def projection_2d(Z, y, out, title, xlab, ylab):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for i, act in enumerate(ACTIVITY_ORDER):
        m = y == i
        ax.scatter(Z[m, 0], Z[m, 1], s=9, marker=ACT_MARKER[act], color=ACT_COLOR[act], alpha=0.55,
                   linewidths=0, label=ACT_SHORT[act])
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(markerscale=1.8, loc="best", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


# ---------- cost and tuning sanity ----------
def time_vs_k(summary, out):
    clfs = list(dict.fromkeys(summary.classifier))
    fig, axes = plt.subplots(2, len(clfs), figsize=(3.2 * len(clfs), 5.6), squeeze=False)
    for j, clf in enumerate(clfs):
        g = summary[summary.classifier == clf]
        sw = g[g.sweep_k.notna()].sort_values("sweep_k")
        full = g[g.reduction == "none"]
        for i, (col, lab) in enumerate([("fit_time_s", "Final fit time (s)"),
                                        ("predict_us_per_window", "Inference (µs / window)")]):
            ax = axes[i, j]
            ax.plot(sw.sweep_k, sw[col], "-o", color=SERIES[0], mec="white", label="PCA-k pipeline")
            if not full.empty:
                ax.axhline(full[col].iloc[0], color=TEXT2, ls="--", lw=1.2, label="All 561 features")
            ax.set_ylim(0, 1.08 * max(sw[col].max(), full[col].max() if not full.empty else 0))
            _log_k_axis(ax, sw.sweep_k.astype(int).tolist())
            ax.tick_params(axis="x", labelsize=7)
            if i == 0:
                ax.set_title(CLASSIFIER_LABELS.get(clf, clf))
            if j == 0:
                ax.set_ylabel(lab)
            if i == 1:
                ax.set_xlabel("k (log scale)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Training and inference cost vs. PCA dimension (scaler + PCA + classifier)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out)


def cv_vs_test(summary, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    markers = ["o", "s", "^", "D"]
    for i, clf in enumerate(dict.fromkeys(summary.classifier)):
        g = summary[summary.classifier == clf]
        ax.scatter(g.cv_macro_f1, g.test_macro_f1, s=26, marker=markers[i % 4], color=SERIES[i],
                   edgecolors="white", linewidths=0.6, label=CLASSIFIER_LABELS.get(clf, clf), zorder=3)
    lo = min(summary.cv_macro_f1.min(), summary.test_macro_f1.min()) - 1
    hi = max(summary.cv_macro_f1.max(), summary.test_macro_f1.max()) + 1
    ax.plot([lo, hi], [lo, hi], color=TEXT2, ls="--", lw=1, label="CV = test")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Subject-grouped 5-fold CV macro-F1 (train subjects)")
    ax.set_ylabel("Test macro-F1 (held-out subjects)")
    ax.set_title("Tuning estimate vs. held-out score, every configuration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)
