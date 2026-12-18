"""Metrics, bootstrap confidence intervals, subgroup (fairness) metrics and the equal-opportunity
threshold post-processing. Written by the team with NumPy (scikit-learn only for ROC-AUC)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"TP": int(((y == 1) & (p == 1)).sum()), "FP": int(((y == 0) & (p == 1)).sum()),
            "TN": int(((y == 0) & (p == 0)).sum()), "FN": int(((y == 1) & (p == 0)).sum())}


def _div(a, b):
    return a / b if b > 0 else np.nan


def metrics(y, pred, proba=None):
    c = confusion(y, pred)
    prec, rec = _div(c["TP"], c["TP"] + c["FP"]), _div(c["TP"], c["TP"] + c["FN"])
    prec0, rec0 = _div(c["TN"], c["TN"] + c["FN"]), _div(c["TN"], c["TN"] + c["FP"])   # for the "not employed" class
    f1 = _div(2 * prec * rec, prec + rec) if not np.isnan(prec + rec) else np.nan
    f1_0 = _div(2 * prec0 * rec0, prec0 + rec0) if not np.isnan(prec0 + rec0) else np.nan
    out = {"Accuracy": _div(c["TP"] + c["TN"], len(y)), "Precision": prec, "Recall": rec, "F1": f1,
           "Macro-F1": np.nanmean([f1, f1_0]) if not (np.isnan(f1) and np.isnan(f1_0)) else np.nan}
    if proba is not None:
        out["ROC-AUC"] = roc_auc_score(y, proba) if len(np.unique(y)) == 2 else np.nan
    return out


def bootstrap_ci(y, pred, proba, B=2000, seed=42):
    """Point estimate and 95% percentile bootstrap interval for every metric (resampling test rows)."""
    y, pred, proba = np.asarray(y), np.asarray(pred), np.asarray(proba)
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            rows.append(metrics(y[i], pred[i], proba[i]))
    bt = pd.DataFrame(rows)
    return pd.DataFrame({"Value": pd.Series(metrics(y, pred, proba)),
                         "CI 2.5%": bt.quantile(0.025), "CI 97.5%": bt.quantile(0.975)})


def group_metrics(y, pred, groups):
    """Per-group: size, recorded employment rate, predicted (selection) rate, accuracy, TPR, FPR, FNR."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups, dtype=object)
    rows = {}
    for g in pd.unique(groups[pd.notna(groups)]):
        m = groups == g
        c = confusion(y[m], pred[m])
        rows[g] = {"n": int(m.sum()), "Recorded employed": y[m].mean(), "Predicted employed": pred[m].mean(),
                   "Accuracy": (y[m] == pred[m]).mean(),
                   "TPR (recall)": _div(c["TP"], c["TP"] + c["FN"]), "FPR": _div(c["FP"], c["FP"] + c["TN"]),
                   "FNR": _div(c["FN"], c["FN"] + c["TP"])}
    return pd.DataFrame(rows).T.sort_index()


def gap_with_ci(y, pred, groups, metric="TPR (recall)", B=2000, seed=42):
    """Difference between the largest and smallest group value of a metric, with a bootstrap interval."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups, dtype=object)
    point = group_metrics(y, pred, groups)[metric].astype(float)
    rng = np.random.RandomState(seed)
    gaps = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        v = group_metrics(y[i], pred[i], groups[i])[metric].astype(float)
        if v.notna().sum() == len(point):
            gaps.append(v.max() - v.min())
    return point.max() - point.min(), np.quantile(gaps, 0.025), np.quantile(gaps, 0.975)


def tpr_at(y, proba, thr):
    y, proba = np.asarray(y), np.asarray(proba)
    pos = y == 1
    return (proba[pos] >= thr).mean() if pos.any() else np.nan


def equal_opportunity_thresholds(y, proba, groups, target_tpr):
    """For each group pick the highest threshold whose TPR (recall) reaches target_tpr.
    Equal opportunity (Hardt et al., 2016): people who ARE employed should have the same chance of being
    recognised as employed, whatever their group. Thresholds are learned on out-of-fold training predictions."""
    y, proba, groups = np.asarray(y), np.asarray(proba), np.asarray(groups, dtype=object)
    thr = {}
    for g in pd.unique(groups):
        m = groups == g
        cands = np.unique(np.r_[proba[m], 0.0, 1.0])[::-1]          # from strict to lenient
        chosen = 0.0
        for t in cands:
            if tpr_at(y[m], proba[m], t) >= target_tpr:
                chosen = t
                break
        thr[g] = float(chosen)
    return thr


def apply_group_thresholds(proba, groups, thr):
    groups = np.asarray(groups, dtype=object)
    t = np.array([thr[g] for g in groups])
    return (np.asarray(proba) >= t).astype(int)
