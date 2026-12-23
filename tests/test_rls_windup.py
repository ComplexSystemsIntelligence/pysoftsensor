"""Recursive least squares must survive long periods without excitation."""

import numpy as np
import pytest

from pysoftsensor.adapt import RLSRegressor
from pysoftsensor.estimation import ConstrainedRLS

W = np.array([1.0, 2.0, -1.0])


def _constant_inputs(m, rng, n=1000):
    for _ in range(n):
        x = np.full((1, 3), 0.5)
        m.partial_fit(x, x @ W + 0.1 * rng.normal(size=1))
    return m


def test_rls_regressor_does_not_wind_up():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    m = _constant_inputs(RLSRegressor(forgetting=0.95).fit(X, X @ W + 0.1 * rng.normal(size=200)), rng)
    Xt = rng.normal(size=(500, 3))
    assert np.sqrt(np.mean((m.predict(Xt) - Xt @ W) ** 2)) < 0.1
    np.testing.assert_array_equal(m.P_, m.P_.T)
    # new information is still learned afterwards
    X2 = rng.normal(size=(200, 3))
    m.partial_fit(X2, X2 @ (2 * W))
    assert np.sqrt(np.mean((m.predict(Xt) - Xt @ (2 * W)) ** 2)) < 0.05


def test_protection_can_be_switched_off_and_is_inactive_with_excitation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X @ W + 0.1 * rng.normal(size=200)
    assert np.trace(_constant_inputs(RLSRegressor(0.95, max_trace=None).fit(X, y), rng).P_) > 1e6
    X2 = rng.normal(size=(500, 3))
    y2 = X2 @ W + 0.1 * rng.normal(size=500)
    a = RLSRegressor(0.98).fit(X, y).partial_fit(X2, y2)
    b = RLSRegressor(0.98, max_trace=None).fit(X, y).partial_fit(X2, y2)
    np.testing.assert_allclose(a.theta_, b.theta_, rtol=1e-9)


def test_constrained_rls_with_the_automatic_limit():
    est = ConstrainedRLS(np.zeros(2), forgetting=0.95, P0=10.0, max_trace="auto")
    for _ in range(2000):
        est.update([1.0, 1.0], 1.0)
    assert np.trace(est.P_) < 300
    with pytest.raises(ValueError):
        ConstrainedRLS(np.zeros(2), max_trace="yes")
