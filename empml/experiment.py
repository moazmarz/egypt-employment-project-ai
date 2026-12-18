"""The experiment, stage by stage. The notebook calls these functions one section at a time and explains
each result."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg
from .evaluation import (apply_group_thresholds, bootstrap_ci, equal_opportunity_thresholds, gap_with_ci,
                         group_metrics, metrics)
from .scratch import DecisionTreeCART, LogisticRegressionGD

CANDIDATES = ["k-NN", "Logistic Regression (own)", "Decision Tree (own)", "Random Forest"]


# ---------------------------------------------------------------- split
def split(X, y, G, seed=cfg.SEED):
    """70 / 15 / 15 split, stratified on employment status x gender so that every part has the same
    mix of employed/not-employed men and women (important for the fairness analysis)."""
    strata = y.astype(str) + "_" + G["Gender"].astype(str)
    X_trv, X_te, y_trv, y_te = train_test_split(X, y, test_size=0.15, stratify=strata, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_trv, y_trv, test_size=0.15 / 0.85,
                                              stratify=strata.loc[X_trv.index], random_state=seed)
    assert not (set(X_tr.index) & set(X_va.index) | set(X_tr.index) & set(X_te.index) | set(X_va.index) & set(X_te.index))
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# ---------------------------------------------------------------- models
def pipe(model):
    """Median imputation and standardisation are fitted on the training rows of each fit only."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", model)])


def model_grids(seed=cfg.SEED):
    return {
        "k-NN": (pipe(KNeighborsClassifier()),
                 {"model__n_neighbors": [5, 11, 21, 31, 51, 75], "model__weights": ["uniform", "distance"]}),
        "Logistic Regression (own)": (pipe(LogisticRegressionGD(lr=0.5, max_iter=5000, tol=1e-8)),
                                      {"model__lam": [0.01, 0.1, 1, 10, 30, 100, 300]}),
        "Decision Tree (own)": (pipe(DecisionTreeCART()),
                                {"model__max_depth": [1, 2, 3, 4, 5, 6, 8], "model__min_samples_leaf": [1, 10, 20, 40]}),
        "Random Forest": (pipe(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
                          {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10, 20],
                           "model__max_features": ["sqrt", 0.5]}),
    }


def cv_folds(seed=cfg.SEED):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def tune(X_tr, y_tr, scoring="f1_macro"):
    """Grid search with 5-fold cross-validation on the TRAINING set only."""
    searches = {}
    for name, (p, grid) in model_grids().items():
        searches[name] = GridSearchCV(p, grid, scoring=scoring, cv=cv_folds(), n_jobs=-1).fit(X_tr, y_tr)
    table = pd.DataFrame({n: {"Best parameters": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
                              "CV macro-F1": s.best_score_,
                              "CV std": s.cv_results_["std_test_score"][s.best_index_]}
                          for n, s in searches.items()}).T
    return searches, table


def baseline(X_tr, y_tr):
    return pipe(DummyClassifier(strategy="most_frequent")).fit(X_tr, y_tr)


# ---------------------------------------------------------------- validation comparison & selection
def compare_on_validation(searches, base, X_va, y_va):
    models = {"Majority baseline": base, **{n: s.best_estimator_ for n, s in searches.items()}}
    rows, preds, probas = {}, {}, {}
    for n, m in models.items():
        preds[n], probas[n] = m.predict(X_va), m.predict_proba(X_va)[:, 1]
        rows[n] = metrics(y_va, preds[n], probas[n])
    table = pd.DataFrame(rows).T
    # Selection rule, fixed before looking at the test set: highest validation macro-F1, then ROC-AUC
    best = table.loc[CANDIDATES].sort_values(["Macro-F1", "ROC-AUC"], ascending=False).index[0]
    return table, preds, probas, best


# ---------------------------------------------------------------- feature-block ablation
def block_ablation(searches, X_tr, y_tr):
    """Add the feature blocks one at a time and measure 5-fold CV macro-F1 on the training set
    (best hyper-parameters of each model kept fixed). Shows which kind of information helps."""
    rows, used = [], []
    for block, cols in cfg.BLOCKS.items():
        used = used + cols
        row = {"Blocks used": " + ".join(list(cfg.BLOCKS)[:len(rows) + 1]), "Last block added": block,
               "Features": len(used)}
        for n in ["Logistic Regression (own)", "Decision Tree (own)", "Random Forest"]:
            s = cross_val_score(clone(searches[n].best_estimator_), X_tr[used], y_tr, cv=cv_folds(), scoring="f1_macro")
            row[n] = s.mean()
        rows.append(row)
    no_gender = [c for c in cfg.ALL_FEATURES if c != "female"]
    row = {"Blocks used": "All blocks, gender removed", "Last block added": "(gender removed)", "Features": len(no_gender)}
    for n in ["Logistic Regression (own)", "Decision Tree (own)", "Random Forest"]:
        row[n] = cross_val_score(clone(searches[n].best_estimator_), X_tr[no_gender], y_tr, cv=cv_folds(),
                                 scoring="f1_macro").mean()
    rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- final test (once)
def final_test(searches, best, X_tr, X_va, X_te, y_tr, y_va, y_te):
    X_trv, y_trv = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    model = clone(searches[best].best_estimator_).fit(X_trv, y_trv)        # re-fit on train + validation
    pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    return model, pred, proba, bootstrap_ci(y_te, pred, proba)


def importance(model, X_va, y_va):
    pi = permutation_importance(model, X_va, y_va, scoring="f1_macro", n_repeats=30, random_state=cfg.SEED)
    return pd.DataFrame({"Importance": pi.importances_mean, "Std": pi.importances_std},
                        index=X_va.columns).sort_values("Importance", ascending=False)


# ---------------------------------------------------------------- error analysis
def error_table(G_te, y_te, pred, proba):
    T = G_te.copy()
    T["Recorded"] = np.where(y_te.values == 1, "Employed", "Not employed")
    T["Predicted"] = np.where(pred == 1, "Employed", "Not employed")
    T["P(employed)"] = proba.round(3)
    T["Outcome"] = np.select([(y_te.values == 0) & (pred == 1), (y_te.values == 1) & (pred == 0)],
                             ["False positive", "False negative"], "Correct")
    return T


# ---------------------------------------------------------------- fairness and mitigation
def fairness_report(G_te, y_te, pred, attrs=("Gender", "Age group", "Area", "Region"), min_n=15):
    out = {}
    for a in attrs:
        g = G_te[a].fillna("Unknown").values
        tab = group_metrics(y_te.values, pred, g)
        out[a] = tab[tab["n"] >= min_n]
    return out


def mitigation(searches, best, X_tr, X_va, X_te, y_tr, y_va, y_te, G_tr, G_va, G_te):
    """Compare three versions of the selected model on the test set:
    A) as trained; B) 'fairness through unawareness' (gender removed from the inputs);
    C) equal-opportunity thresholds: one threshold per gender, chosen on out-of-fold predictions
       of train+validation so that both genders reach the same recall as the overall model."""
    X_trv, y_trv = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
    g_trv = pd.concat([G_tr, G_va])["Gender"].values
    g_te = G_te["Gender"].values
    base_est = searches[best].best_estimator_
    res, preds = {}, {}

    A = clone(base_est).fit(X_trv, y_trv)
    pA = A.predict_proba(X_te)[:, 1]
    preds["A) Original model"] = (pA >= 0.5).astype(int)

    cols = [c for c in X_tr.columns if c not in cfg.SENSITIVE]
    B = clone(base_est).fit(X_trv[cols], y_trv)
    preds["B) Gender removed"] = B.predict(X_te[cols])

    oof = cross_val_predict(clone(base_est), X_trv, y_trv, cv=cv_folds(), method="predict_proba")[:, 1]
    target = ((oof >= 0.5) & (y_trv.values == 1)).sum() / (y_trv.values == 1).sum()      # overall recall
    thr = equal_opportunity_thresholds(y_trv.values, oof, g_trv, target)
    preds["C) Equal-opportunity thresholds"] = apply_group_thresholds(pA, g_te, thr)

    for name, p in preds.items():
        gm = group_metrics(y_te.values, p, g_te)
        m = metrics(y_te.values, p)
        res[name] = {"Accuracy": m["Accuracy"], "Macro-F1": m["Macro-F1"],
                     "Recall men": gm.loc["Male", "TPR (recall)"], "Recall women": gm.loc["Female", "TPR (recall)"],
                     "Recall gap": gm.loc["Male", "TPR (recall)"] - gm.loc["Female", "TPR (recall)"],
                     "FPR men": gm.loc["Male", "FPR"], "FPR women": gm.loc["Female", "FPR"],
                     "Predicted employed men": gm.loc["Male", "Predicted employed"],
                     "Predicted employed women": gm.loc["Female", "Predicted employed"]}
    return pd.DataFrame(res).T, thr, target, preds
