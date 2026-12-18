"""Our metrics and fairness functions on small hand-checked examples."""
import numpy as np

from empml.evaluation import (apply_group_thresholds, equal_opportunity_thresholds, group_metrics, metrics, tpr_at)

y = np.array([1, 1, 1, 0, 0, 1, 0, 0])
p = np.array([1, 0, 1, 0, 1, 1, 0, 0])
g = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])


def test_metrics_by_hand():
    m = metrics(y, p)          # TP=3 FP=1 TN=3 FN=1
    assert m["Accuracy"] == 6 / 8 and m["Precision"] == 3 / 4 and m["Recall"] == 3 / 4
    assert np.isclose(m["Macro-F1"], 0.75)


def test_group_metrics_by_hand():
    t = group_metrics(y, p, g)
    assert t.loc["a", "TPR (recall)"] == 2 / 3 and t.loc["b", "TPR (recall)"] == 1.0
    assert t.loc["a", "FPR"] == 0.0 and t.loc["b", "FPR"] == 1 / 3
    assert t.loc["a", "n"] == 4


def test_equal_opportunity_thresholds_reach_target():
    rng = np.random.RandomState(1)
    yy = rng.randint(0, 2, 400)
    gg = np.where(rng.rand(400) < 0.5, "F", "M")
    proba = np.clip(0.3 * yy + 0.2 * (gg == "M") + 0.4 * rng.rand(400), 0, 1)
    thr = equal_opportunity_thresholds(yy, proba, gg, 0.8)
    for k in ("F", "M"):
        assert tpr_at(yy[gg == k], proba[gg == k], thr[k]) >= 0.8
    pred = apply_group_thresholds(proba, gg, thr)
    assert set(np.unique(pred)) <= {0, 1}
