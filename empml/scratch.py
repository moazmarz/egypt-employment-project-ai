"""Algorithms implemented by the team from scratch (NumPy only).

1. LogisticRegressionGD - logistic regression trained by batch gradient descent with L2 regularisation.
   (course topics: supervised learning + optimisation)
2. DecisionTreeCART    - a CART classification tree grown greedily with the Gini impurity.
   (course topics: supervised learning + greedy search over splits)

Both follow the scikit-learn interface (fit / predict / predict_proba / get_params), so they can be
used inside a Pipeline and GridSearchCV exactly like library models.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def sigmoid(z):
    z = np.clip(z, -500, 500)                 # avoid overflow in exp
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegressionGD(BaseEstimator, ClassifierMixin):
    """Minimises  J(w,b) = -(1/n) sum[y log p + (1-y) log(1-p)] + (lam/2n) ||w||^2,   p = sigmoid(Xw + b)
    Gradient:     dJ/dw = (1/n) X^T (p - y) + (lam/n) w ,   dJ/db = (1/n) sum(p - y)
    Update:       w <- w - lr * dJ/dw   (the bias is not regularised). Stops when the loss improves by < tol."""

    def __init__(self, lam=1.0, lr=0.1, max_iter=5000, tol=1e-7):
        self.lam, self.lr, self.max_iter, self.tol = lam, lr, max_iter, tol

    def _loss(self, X, y, w, b):
        p = sigmoid(X @ w + b)
        eps = 1e-12
        n = len(y)
        return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + self.lam / (2 * n) * (w @ w)

    def _gradient(self, X, y, w, b):
        n = len(y)
        err = sigmoid(X @ w + b) - y
        return X.T @ err / n + self.lam / n * w, err.mean()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        t = (np.asarray(y) == self.classes_[1]).astype(float)
        w, b = np.zeros(X.shape[1]), 0.0
        self.loss_history_ = [self._loss(X, t, w, b)]
        for _ in range(self.max_iter):
            gw, gb = self._gradient(X, t, w, b)
            w -= self.lr * gw
            b -= self.lr * gb
            self.loss_history_.append(self._loss(X, t, w, b))
            if abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.tol:
                break
        self.coef_, self.intercept_ = w, b
        self.n_iter_ = len(self.loss_history_) - 1
        return self

    def predict_proba(self, X):
        p1 = sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "counts", "gain")

    def __init__(self, counts):
        self.feature, self.threshold, self.left, self.right, self.counts, self.gain = None, None, None, None, counts, 0.0

    @property
    def is_leaf(self):
        return self.feature is None


def gini(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return 1.0 - np.sum(p ** 2)


class DecisionTreeCART(BaseEstimator, ClassifierMixin):
    """Binary CART tree. At every node we try every feature and every threshold (midpoints between
    sorted distinct values) and keep the split with the largest decrease in weighted Gini impurity.
    Growth stops at max_depth, when a node has fewer than min_samples_split rows, when a child would
    have fewer than min_samples_leaf rows, or when no split reduces the impurity."""

    def __init__(self, max_depth=3, min_samples_split=2, min_samples_leaf=1):
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf

    def _best_split(self, X, y):
        n, k = len(y), len(self.classes_)
        parent = gini(np.bincount(y, minlength=k))
        best = (None, None, 0.0)                     # feature, threshold, gain
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            xs, ys = X[order, j], y[order]
            left = np.zeros((n, k))
            left[np.arange(n), ys] = 1
            left = np.cumsum(left, axis=0)[:-1]      # row i = class counts of rows 0..i (cut after row i)
            right = np.bincount(ys, minlength=k) - left   # class counts of the remaining rows
            nl = np.arange(1, n, dtype=float)        # size of the left child for each cut position
            nr = n - nl
            gini_l = 1 - ((left / nl[:, None]) ** 2).sum(1)
            gini_r = 1 - ((right / nr[:, None]) ** 2).sum(1)
            gain = parent - (nl * gini_l + nr * gini_r) / n
            valid = (xs[:-1] != xs[1:]) & (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
            if not valid.any():
                continue
            gain[~valid] = -np.inf
            i = int(np.argmax(gain))                 # first best cut (ties -> smallest threshold)
            if gain[i] > best[2] + 1e-12:
                best = (j, (xs[i] + xs[i + 1]) / 2.0, gain[i])
        return best

    def _grow(self, X, y, depth):
        node = _Node(np.bincount(y, minlength=len(self.classes_)))
        if (self.max_depth is not None and depth >= self.max_depth) or len(y) < self.min_samples_split \
                or gini(node.counts) == 0:
            return node
        j, thr, gain = self._best_split(X, y)
        if j is None:
            return node
        mask = X[:, j] <= thr
        node.feature, node.threshold, node.gain = j, thr, gain * len(y)
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self.root_ = self._grow(X, yi, 0)
        # impurity-based importance: total weighted Gini decrease per feature, normalised
        imp = np.zeros(X.shape[1])
        stack = [self.root_]
        while stack:
            nd = stack.pop()
            if not nd.is_leaf:
                imp[nd.feature] += nd.gain
                stack += [nd.left, nd.right]
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def _leaf(self, x):
        nd = self.root_
        while not nd.is_leaf:
            nd = nd.left if x[nd.feature] <= nd.threshold else nd.right
        return nd

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = np.array([self._leaf(x).counts for x in X], dtype=float)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def n_leaves(self):
        stack, n = [self.root_], 0
        while stack:
            nd = stack.pop()
            if nd.is_leaf:
                n += 1
            else:
                stack += [nd.left, nd.right]
        return n

    def describe(self, feature_names, scaler=None, node=None, depth=0):
        """Readable if/else rules. If the StandardScaler is given, thresholds are shown in original units."""
        node = node or self.root_
        pad = "    " * depth
        if node.is_leaf:
            p = node.counts / node.counts.sum()
            return f"{pad}-> predict {'Employed' if p[1] >= 0.5 else 'Not employed'}  (P(employed)={p[1]:.2f}, n={int(node.counts.sum())})\n"
        thr = node.threshold
        if scaler is not None:
            thr = thr * scaler.scale_[node.feature] + scaler.mean_[node.feature]
        name = feature_names[node.feature]
        return (f"{pad}if {name} <= {thr:.2f}:\n" + self.describe(feature_names, scaler, node.left, depth + 1)
                + f"{pad}else:  ({name} > {thr:.2f})\n" + self.describe(feature_names, scaler, node.right, depth + 1))
