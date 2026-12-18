"""All figures (saved as PNG in outputs/figs). One consistent style: two main colours, light grid, gray text."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#8a8a8a"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
FIG_DIR = "outputs/figs"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": "#444444", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", facecolor="white")


def _rate_bars(ax, G, y, col, title, order=None):
    t = pd.DataFrame({"g": G[col], "y": y}).dropna().groupby("g")["y"].agg(["mean", "count"])
    if order:
        t = t.reindex([o for o in order if o in t.index])
    ax.bar(range(len(t)), t["mean"], color=BLUE, width=0.6)
    ax.axhline(y.mean(), color=GRAY, ls="--", lw=1)
    for i, (m, n) in enumerate(zip(t["mean"], t["count"])):
        ax.text(i, m + 0.02, f"{m:.0%}\nn={n}", ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(t.index, rotation=0, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title(title)
    ax.set_ylabel("share employed")


def eda_rates(G, y):
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    _rate_bars(ax[0], G, y, "Gender", "By gender")
    _rate_bars(ax[1], G, y, "Age group", "By age group", ["18-29", "30-44", "45-59", "60+"])
    _rate_bars(ax[2], G, y, "Education", "By education", ["Primary or less", "Secondary", "University"])
    _rate_bars(ax[3], G, y, "Region", "By region", ["Urban governorates", "Lower Egypt", "Upper Egypt", "Frontier"])
    ax[3].tick_params(axis="x", labelrotation=15)
    save("01_employment_rates")


def gender_by_education(G, y):
    t = pd.DataFrame({"Gender": G["Gender"], "Education": G["Education"], "y": y}).dropna()
    t = t.groupby(["Education", "Gender"])["y"].mean().unstack().reindex(["Primary or less", "Secondary", "University"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(t))
    for k, (g, c) in enumerate([("Male", BLUE), ("Female", ORANGE)]):
        ax.bar(x + (k - 0.5) * 0.36, t[g], width=0.34, color=c, label=g)
        for i, v in enumerate(t[g]):
            ax.text(i + (k - 0.5) * 0.36, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(t.index)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("share employed")
    ax.set_title("Employment rate by education and gender")
    ax.legend(loc="upper left")
    save("02_gender_by_education")


def correlations(X, y):
    r = pd.concat([X, y], axis=1).corr(method="spearman")[y.name].drop(y.name).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ax.barh(r.index, r.values, color=[ORANGE if v < 0 else BLUE for v in r.values], height=0.6)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_title("Spearman correlation of each feature with 'employed'")
    ax.tick_params(axis="y", labelsize=8)
    save("03_feature_correlations")
    return r


def loss_curve(model):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(model.loss_history_, color=BLUE, lw=2)
    ax.set_xlabel("gradient-descent iteration")
    ax.set_ylabel("regularised log-loss (training)")
    ax.set_title("Our logistic regression: training loss")
    save("04_logreg_loss_curve")


def tuning_curves(searches):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    r = pd.DataFrame(searches["k-NN"].cv_results_)
    for (w, d), c in zip(r.groupby("param_model__weights"), [BLUE, ORANGE]):
        ax[0].plot(d["param_model__n_neighbors"].astype(int), d["mean_test_score"], marker="o", ms=5, lw=2, color=c, label=w)
    ax[0].set_xlabel("k (neighbours)")
    ax[0].set_title("k-NN")
    ax[0].legend()
    r = pd.DataFrame(searches["Logistic Regression (own)"].cv_results_)
    ax[1].semilogx(r["param_model__lam"].astype(float), r["mean_test_score"], marker="o", ms=5, lw=2, color=BLUE)
    ax[1].set_xlabel("L2 strength lambda (log scale)")
    ax[1].set_title("Logistic regression (own)")
    r = pd.DataFrame(searches["Decision Tree (own)"].cv_results_)
    for (leaf, d), c in zip(r.groupby("param_model__min_samples_leaf"), SERIES):
        ax[2].plot(d["param_model__max_depth"].astype(int), d["mean_test_score"], marker="o", ms=5, lw=2, color=c,
                   label=f"min leaf {leaf}")
    ax[2].set_xlabel("max depth")
    ax[2].set_title("Decision tree (own)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_ylabel("CV macro-F1 (training set)")
    save("05_tuning_curves")


def roc_validation(y_va, probas, names):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for n, c in zip(names, SERIES):
        f, t, _ = roc_curve(y_va, probas[n])
        ax.plot(f, t, lw=2, color=c, label=n)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--", label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_title("ROC curves on the validation set")
    ax.legend(fontsize=8, loc="lower right")
    save("06_roc_validation")


def block_ablation(table):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = ["+ Demographics", "+ Living cond.", "+ Assets", "+ Housing", "+ Civic life", "All, no gender"]
    x = np.arange(len(table))
    for k, (n, c) in enumerate(zip(["Logistic Regression (own)", "Decision Tree (own)", "Random Forest"], SERIES)):
        ax.plot(x, table[n], marker="o", ms=6, lw=2, color=c, label=n)
    ax.axvspan(len(table) - 1.5, len(table) - 0.5, color="#f5f5f5", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("CV macro-F1 (training set)")
    ax.set_title("Adding feature blocks one at a time")
    ax.legend(fontsize=8, loc="lower left")
    save("07_block_ablation")


def test_results(y_te, pred, proba, name):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(cm, cmap="Blues")
    ax[0].grid(False)
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                       color="white" if cm[i, j] > cm.max() / 2 else "#222222")
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["Not employed", "Employed"])
    ax[0].set_yticks([0, 1])
    ax[0].set_yticklabels(["Not employed", "Employed"])
    ax[0].set_xlabel("predicted")
    ax[0].set_ylabel("recorded")
    ax[0].set_title(f"{name}: test confusion matrix")
    f, t, _ = roc_curve(y_te, proba)
    ax[1].plot(f, t, color=BLUE, lw=2)
    ax[1].plot([0, 1], [0, 1], color="#bbbbbb", ls="--", lw=1)
    ax[1].set_xlabel("false positive rate")
    ax[1].set_ylabel("true positive rate")
    ax[1].set_title("Test ROC curve")
    save("08_test_results")


def importance(imp, top=12):
    t = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(t.index, t["Importance"], xerr=t["Std"], color=BLUE, height=0.6, error_kw={"ecolor": "#888888", "lw": 1})
    ax.set_xlabel("drop in validation macro-F1 when the feature is shuffled")
    ax.set_title("Permutation importance (final model)")
    save("09_permutation_importance")


def fairness(fr):
    attrs = list(fr)
    fig, ax = plt.subplots(1, len(attrs), figsize=(4 * len(attrs), 3.8), sharey=True)
    for a, axx in zip(attrs, ax):
        t = fr[a]
        x = np.arange(len(t))
        for k, (m, c) in enumerate(zip(["TPR (recall)", "FPR"], [BLUE, ORANGE])):
            axx.bar(x + (k - 0.5) * 0.36, t[m].astype(float), width=0.34, color=c, label=m)
        for i, n in enumerate(t["n"]):
            axx.text(i, 1.03, f"n={int(n)}", ha="center", fontsize=8, color="#555555")
        axx.set_xticks(x)
        axx.set_xticklabels(t.index, fontsize=8, rotation=10)
        axx.set_ylim(0, 1.12)
        axx.set_title(f"By {a.lower()}")
    ax[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.95))
    save("10_fairness_by_group")


def mitigation(table):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(table))
    short = ["A) Original", "B) Gender removed", "C) Equal-opp. thresholds"]
    for k, (col, c) in enumerate(zip(["Recall men", "Recall women"], [BLUE, ORANGE])):
        ax[0].bar(x + (k - 0.5) * 0.36, table[col], width=0.34, color=c, label=col)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(short, fontsize=8)
    ax[0].set_ylim(0, 1.1)
    ax[0].set_title("Recall (employed people recognised) by gender")
    ax[0].legend(fontsize=8)
    for k, (col, c) in enumerate(zip(["Accuracy", "Macro-F1"], [AQUA, VIOLET])):
        ax[1].bar(x + (k - 0.5) * 0.36, table[col], width=0.34, color=c, label=col)
        for i, v in enumerate(table[col]):
            ax[1].text(i + (k - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(short, fontsize=8)
    ax[1].set_ylim(0.5, 0.9)
    ax[1].set_title("Overall performance (test set)")
    ax[1].legend(fontsize=8, loc="upper right")
    save("11_mitigation")
