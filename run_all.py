"""Reproduce every number, table and figure of the project:   python run_all.py
Writes outputs/tables/*.csv, outputs/figs/*.png and outputs/results.json. Seed 42 everywhere (~3 minutes)."""
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from empml import config as cfg, experiment as E, plots as P
from empml.data import load_dataset

os.makedirs("outputs/tables", exist_ok=True)
np.random.seed(cfg.SEED)


def save(t, name):
    t.to_csv(f"outputs/tables/{name}.csv")


R = {}
X, y, G, df, codebook = load_dataset()
R["data"] = {"rows_raw": len(df), "rows_kept": len(y), "employed_share": y.mean(), "features": X.shape[1]}
P.eda_rates(G, y)
P.gender_by_education(G, y)
R["spearman"] = P.correlations(X, y).to_dict()

X_tr, X_va, X_te, y_tr, y_va, y_te = E.split(X, y, G)
G_tr, G_va, G_te = G.loc[X_tr.index], G.loc[X_va.index], G.loc[X_te.index]
R["split"] = {"train": len(y_tr), "validation": len(y_va), "test": len(y_te)}

searches, tune_tbl = E.tune(X_tr, y_tr)
save(tune_tbl, "tuning")
R["tuning"] = {n: {"params": str(r["Best parameters"]), "cv_f1": r["CV macro-F1"], "cv_std": r["CV std"]}
               for n, r in tune_tbl.iterrows()}
P.tuning_curves(searches)
P.loss_curve(searches["Logistic Regression (own)"].best_estimator_.named_steps["model"])

val_tbl, val_pred, val_proba, best = E.compare_on_validation(searches, E.baseline(X_tr, y_tr), X_va, y_va)
save(val_tbl, "validation_comparison")
R["validation"], R["selected"] = val_tbl.to_dict("index"), best
P.roc_validation(y_va, val_proba, E.CANDIDATES)

abl = E.block_ablation(searches, X_tr, y_tr)
save(abl, "block_ablation")
R["ablation"] = abl.to_dict("records")
P.block_ablation(abl)

model, pred, proba, test_tbl = E.final_test(searches, best, X_tr, X_va, X_te, y_tr, y_va, y_te)
save(test_tbl, "test_results")
R["test"] = test_tbl.to_dict("index")
P.test_results(y_te, pred, proba, best)
imp = E.importance(model, X_va, y_va)
save(imp, "permutation_importance")
P.importance(imp)

T = E.error_table(G_te, y_te, pred, proba)
save(T, "test_predictions_with_groups")
save(pd.crosstab(T["Occupation"].fillna("Unknown"), T["Outcome"]), "errors_by_occupation")

fr = E.fairness_report(G_te, y_te, pred)
for a, t in fr.items():
    save(t, f"fairness_{a.replace(' ', '_').lower()}")
P.fairness(fr)
R["fairness_gender"] = fr["Gender"].to_dict("index")
R["gender_recall_gap_ci"] = E.gap_with_ci(y_te.values, pred, G_te["Gender"].values)

mit, thr, target, _ = E.mitigation(searches, best, X_tr, X_va, X_te, y_tr, y_va, y_te, G_tr, G_va, G_te)
save(mit, "mitigation")
R["mitigation"], R["thresholds"], R["target_recall"] = mit.to_dict("index"), thr, target
P.mitigation(mit)

with open("outputs/results.json", "w") as f:
    json.dump(R, f, indent=1, default=float)
print("Selected model:", best)
print(test_tbl.round(3))
print(mit.round(3))
