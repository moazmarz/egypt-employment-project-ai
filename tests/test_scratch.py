"""Our own algorithms must behave correctly and agree with the reference library implementations."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from empml.scratch import DecisionTreeCART, LogisticRegressionGD, gini

rng = np.random.RandomState(0)
X = rng.randn(300, 5)
y = (X[:, 0] - 0.7 * X[:, 1] + 0.3 * rng.randn(300) > 0).astype(int)


def test_gradient_matches_numerical_gradient():
    m = LogisticRegressionGD(lam=2.0)
    w, b, eps = rng.randn(5), 0.3, 1e-6
    gw, gb = m._gradient(X, y, w, b)
    num = np.array([(m._loss(X, y, w + eps * e, b) - m._loss(X, y, w - eps * e, b)) / (2 * eps) for e in np.eye(5)])
    assert np.allclose(gw, num, atol=1e-6)
    assert np.isclose(gb, (m._loss(X, y, w, b + eps) - m._loss(X, y, w, b - eps)) / (2 * eps), atol=1e-6)


def test_loss_decreases_monotonically():
    m = LogisticRegressionGD(lam=1.0, lr=0.5).fit(X, y)
    assert np.all(np.diff(m.loss_history_) <= 1e-12)


@pytest.mark.parametrize("lam", [0.1, 1.0, 10.0])
def test_logreg_matches_sklearn(lam):
    ours = LogisticRegressionGD(lam=lam, lr=0.5, max_iter=50000, tol=1e-12).fit(X, y)
    ref = LogisticRegression(C=1 / lam, max_iter=10000, tol=1e-10).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=1e-3)
    assert (ours.predict(X) == ref.predict(X)).mean() == 1.0


def test_gini():
    assert gini(np.array([5, 5])) == 0.5 and gini(np.array([10, 0])) == 0.0


def test_unlimited_tree_fits_training_data_perfectly():
    assert (DecisionTreeCART(max_depth=None).fit(X, y).predict(X) == y).all()


@pytest.mark.parametrize("depth,leaf", [(1, 1), (2, 1), (3, 10), (4, 20)])
def test_tree_matches_sklearn(depth, leaf):
    ours = DecisionTreeCART(max_depth=depth, min_samples_leaf=leaf).fit(X, y)
    ref = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, y)
    assert (ours.predict(X) == ref.predict(X)).mean() == 1.0
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X))


def test_tree_respects_depth_and_leaf_size():
    t = DecisionTreeCART(max_depth=2, min_samples_leaf=40).fit(X, y)
    assert t.n_leaves() <= 4
    stack = [t.root_]
    while stack:
        n = stack.pop()
        assert n.counts.sum() >= 40
        if not n.is_leaf:
            stack += [n.left, n.right]


def test_probabilities_are_valid():
    for m in (LogisticRegressionGD().fit(X, y), DecisionTreeCART(max_depth=3).fit(X, y)):
        P = m.predict_proba(X)
        assert P.shape == (300, 2) and np.allclose(P.sum(1), 1) and (P >= 0).all()
