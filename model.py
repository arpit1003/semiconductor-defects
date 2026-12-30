"""Ridge logistic regression for rare defects, with all preprocessing learned on training data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

DATA = Path(__file__).parent / "data"


def load():
    """Sensor matrix, defect flag (1 = failed) and time stamps, in production order."""
    X = pd.read_csv(DATA / "secom.data", sep=" ", header=None).to_numpy(float)
    labels = pd.read_csv(DATA / "secom_labels.data", sep=" ", header=None)
    return X, (labels[0] == 1).to_numpy(int), pd.to_datetime(labels[1], format="%d/%m/%Y %H:%M:%S")


class Prepare:
    """Drop unusable sensors, fill gaps with medians, standardise and limit outliers."""

    def fit(self, X):
        """Learn which sensors to keep and their medians, means and standard deviations."""
        present = np.isfinite(X)
        self.keep = present.mean(0) >= 0.5
        self.median = np.nanmedian(X[:, self.keep], axis=0)
        F = np.where(present[:, self.keep], X[:, self.keep], self.median)
        self.mean, self.sd = F.mean(0), F.std(0)
        varies = self.sd > 1e-9
        self.keep[self.keep] = varies
        self.median, self.mean, self.sd = (a[varies] for a in (self.median, self.mean, self.sd))
        return self

    def __call__(self, X):
        X = X[:, self.keep]
        return np.clip((np.where(np.isfinite(X), X, self.median) - self.mean) / self.sd, -5, 5)


def top_sensors(Z, y, k):
    """Indices of the k sensors with the largest absolute Welch t statistic."""
    a, b = Z[y == 1], Z[y == 0]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) + 1e-12
    return np.argsort(-np.abs(a.mean(0) - b.mean(0)) / se, kind="stable")[:k]


def fit_logistic(Z, y, lam):
    """Class-balanced logistic regression with an L2 penalty. Returns (weights, intercept)."""
    w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))

    def loss(b):
        s = Z @ b[:-1] + b[-1]
        g = w * (1 / (1 + np.exp(-np.clip(s, -500, 500))) - y)
        value = (w * (np.logaddexp(0, s) - y * s)).sum() + lam / 2 * (b[:-1] ** 2).sum()
        return value, np.append(Z.T @ g + lam * b[:-1], g.sum())

    b = minimize(loss, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B").x
    return b[:-1], b[-1]


def fit_predict(X, y, X_new, k, lam):
    """Learn everything on (X, y), then score X_new."""
    prep = Prepare().fit(X)
    Z = prep(X)
    cols = top_sensors(Z, y, k)
    coef, b0 = fit_logistic(Z[:, cols], y, lam)
    return prep(X_new)[:, cols] @ coef + b0


def auc(y, s):
    """Chance that a random failed item scores higher than a random good one."""
    r, n1 = rankdata(s), y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def average_precision(y, s):
    """Mean precision at the rank of each failed item."""
    hit = y[np.argsort(-s, kind="stable")]
    return float((np.cumsum(hit) / np.arange(1, len(y) + 1))[hit == 1].mean())


def caught(y, s, share):
    """Share of failures found by inspecting the highest-scoring `share` of items."""
    n = int(round(share * len(y)))
    return float(y[np.argsort(-s, kind="stable")][:n].sum() / y.sum())


def folds(y, k, rng):
    """Stratified random fold number for each item."""
    out = np.empty(len(y), int)
    for c in (0, 1):
        i = rng.permutation(np.flatnonzero(y == c))
        out[i] = np.arange(len(i)) % k
    return out


def cross_validate(X, y, k, lam, rng, leak=False, n_folds=5):
    """Mean fold AUC. With leak=True, sensors are chosen on all data first, which is wrong."""
    if leak:
        prep = Prepare().fit(X)
        X = prep(X)[:, top_sensors(prep(X), y, k)]
    f = folds(y, n_folds, rng)
    return float(np.mean([auc(y[f == i], fit_predict(X[f != i], y[f != i], X[f == i], k, lam))
                          for i in range(n_folds)]))
