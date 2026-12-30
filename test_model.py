import numpy as np
import pytest

from model import (
    Prepare,
    auc,
    average_precision,
    caught,
    cross_validate,
    fit_logistic,
    fit_predict,
    folds,
    load,
    top_sensors,
)

rng = np.random.default_rng(0)


def test_data_shape_and_order():
    X, y, time = load()
    assert X.shape == (1567, 590) and y.sum() == 104
    assert time.is_monotonic_increasing


def test_metrics_on_known_cases():
    y, s = np.array([1, 0, 1, 0]), np.array([4.0, 3.0, 2.0, 1.0])
    assert auc(y, s) == 0.75
    assert auc(y, np.ones(4)) == 0.5
    assert average_precision(y, s) == pytest.approx((1 + 2 / 3) / 2)
    assert caught(y, s, 0.5) == 0.5


def test_prepare_uses_training_data_only():
    X = rng.normal(size=(50, 4))
    X[:, 1] = 3.0
    X[:30, 2] = np.nan
    X[0, 0] = np.nan
    prep = Prepare().fit(X)
    assert prep.keep.tolist() == [True, False, False, True]
    a = prep(X[:5])
    prep(X * 100)
    assert np.isfinite(a).all() and np.array_equal(a, prep(X[:5]))


def test_model_finds_informative_sensor():
    X = rng.normal(size=(400, 30))
    y = (X[:, 7] + 0.5 * rng.normal(size=400) > 1).astype(int)
    assert top_sensors(X, y, 1)[0] == 7
    assert auc(y[200:], fit_predict(X[:200], y[:200], X[200:], 5, 0.01)) > 0.9


def test_logistic_gradient_is_zero_at_solution():
    Z = rng.normal(size=(200, 3))
    y = (rng.random(200) < 0.3).astype(int)
    coef, b0 = fit_logistic(Z, y, 0.1)
    w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (200 - y.sum()))
    g = w * (1 / (1 + np.exp(-(Z @ coef + b0))) - y)
    assert np.abs(Z.T @ g + 0.1 * coef).max() < 1e-4 and abs(g.sum()) < 1e-4


def test_folds_are_stratified():
    y = np.array([1] * 10 + [0] * 90)
    f = folds(y, 5, np.random.default_rng(1))
    assert [y[f == i].sum() for i in range(5)] == [2] * 5


def test_leakage_inflates_score_on_pure_noise():
    r = np.random.default_rng(2)
    X, y = r.normal(size=(200, 500)), np.array([1] * 40 + [0] * 160)
    honest = cross_validate(X, y, 10, 0.1, np.random.default_rng(3))
    leaky = cross_validate(X, y, 10, 0.1, np.random.default_rng(3), leak=True)
    assert abs(honest - 0.5) < 0.15 and leaky > 0.7
