"""Tests of pysoftsensor: every module on small, deterministic data."""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

import pysoftsensor as pss

INPUTS = ["T_tray6", "T_tray12", "T_bottom", "P_top"]


@pytest.fixture(scope="module")
def column():
    return pss.datasets.make_column(days=90, seed=7)


@pytest.fixture(scope="module")
def sensor(column):
    dev, _ = column.split("2026-03-01")
    lab = dev.lab[~pss.prep.lab_outliers(dev.lab, n_sigmas=5)]
    m = TransformedTargetRegressor(pss.models.PLSRegressor(), func=np.log, inverse_func=np.exp)
    return pss.SoftSensor(m, INPUTS, window="30min", output_limits="auto",
                          name="C4", target="C4_bottom", unit="mol %").fit(dev.process, lab)


def test_datasets_deterministic_and_complete():
    a = pss.datasets.make_column(days=20, seed=3)
    b = pss.datasets.make_column(days=20, seed=3)
    pd.testing.assert_frame_equal(a.process, b.process)
    assert {"sample_time", "result_time", "value"} <= set(a.lab.columns)
    assert (a.lab.result_time > a.lab.sample_time).all()
    assert a.truth.C4_bottom.gt(0).all()
    p = pss.datasets.make_polymer(days=20)
    assert p.truth.MI.gt(0).all() and len(p.lab) > 50
    s = pss.datasets.make_spectra(n=60, n_wl=80)
    assert s.meta["spectra"].shape == (60, 80)


def test_prep_cleaning_and_alignment(column):
    x = column.process["F_reflux"].iloc[:2000]
    f, m = pss.prep.hampel(x, "1h", 4)
    assert m.sum() > 0 and f.notna().all()
    fl = pss.prep.flatline(column.process[["T_tray6"]].iloc[:500], "1h")
    assert fl.shape == (500, 1)
    tab = pss.prep.align_lab(column.process, column.lab, window="30min", inputs=INPUTS)
    assert list(tab.columns[:4]) == INPUTS and "y" in tab
    rep = pss.prep.quality_report(column.process.iloc[:3000])
    assert "missing %" in rep
    lag, curve = pss.prep.estimate_delay(column.process["T_tray6"], column.process["T_bottom"], "1h")
    assert isinstance(lag, pd.Timedelta) and len(curve) > 3


def test_mixing_filter_and_lags():
    idx = pd.date_range("2026-01-01", periods=200, freq="10min")
    u = pd.Series(np.r_[np.zeros(20), np.ones(180)], index=idx)
    y = pss.prep.mixing_filter(u, 2.0)
    k = 20 + 12  # two hours after the step: ~63 %
    assert 0.55 < y.iloc[k] < 0.72
    L = pss.prep.LagFeatures((0, 1, 3)).fit(np.arange(20).reshape(10, 2))
    assert L.transform(np.arange(20).reshape(10, 2)).shape == (10, 6)


def test_models_fit_predict():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = 2 * X.a - X.b + np.sin(X.c) + rng.normal(0, 0.1, 200)
    for m in [pss.models.PLSRegressor(), pss.models.LWPLS(2, 1.0), pss.models.JITRegressor(40),
              pss.models.SplineGAM(),
              pss.models.HybridRegressor(lambda X: 2 * np.asarray(X)[:, 0], Ridge(1.0))]:
        m.fit(X.iloc[:150], y.iloc[:150])
        e = pss.validate.metrics(y.iloc[150:], m.predict(X.iloc[150:]))
        assert e["R2"] > 0.6, (m, e)
    gam = pss.models.SplineGAM().fit(X, y)
    assert set(gam.shape_functions()) == set("abcd")
    v = pss.select.vip(pss.models.PLSRegressor(2).fit(X, y).pls_, X.columns)
    assert v.index[0] == "a"


def test_select(column):
    tab = pss.prep.align_lab(column.process, column.lab, inputs=INPUTS + ["F_feed"])
    r = pss.select.rank_inputs(tab[INPUTS + ["F_feed"]], tab.y, "mi")
    assert len(r) == 5
    cov = pd.DataFrame(np.cov(np.c_[tab[INPUTS], tab.y].T), index=INPUTS + ["y"],
                       columns=INPUTS + ["y"])
    pl = pss.select.greedy_sensor_placement(cov, "y", 2)
    assert pl["explained"].is_monotonic_increasing


def test_reconcile_detects_gross_error():
    A = pss.reconcile.unit_balance_matrix(["F1", "F2", "F3"], {"mixer": (["F1", "F2"], ["F3"])})
    r = pss.reconcile.reconcile([10.0, 5.0, 15.2], [0.1, 0.1, 0.1], A)
    assert abs((A.to_numpy() @ r.x_hat.to_numpy())[0]) < 1e-9 and not r.gross_error
    r2 = pss.reconcile.reconcile([10.0, 5.0, 17.0], [0.1, 0.1, 0.1], A)
    assert r2.gross_error


def test_validation_tools():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, 3)))
    y = X[0] + rng.normal(0, 0.2, 300)
    splits = list(pss.validate.BlockedTimeSplit(4, gap=5).split(X))
    assert all(tr.max() < te.min() for tr, te in splits)
    c = pss.validate.SplitConformal(Ridge(), alpha=0.1).fit(X, y)
    iv = c.predict_interval(X)
    cover = ((y >= iv.lo) & (y <= iv.hi)).mean()
    assert 0.8 < cover < 0.99


def test_analyser_check(column):
    rep = pss.validate.analyser_check(column.analyser["value"], column.lab)
    assert rep.summary()["pairs"] > 50


def test_monitoring_charts():
    rng = np.random.default_rng(2)
    r = np.r_[rng.normal(0, 1, 100), rng.normal(1.5, 1, 50)]
    e = pss.monitor.EWMA(0.2).fit(r[:100]).run(r)
    assert e.alarm.iloc[100:].any() and not e.alarm.iloc[:60].any()
    c = pss.monitor.CUSUM().fit(r[:100]).run(r)
    assert c.alarm.iloc[100:].any()
    assert pss.monitor.psi(r[:100], r[:100]) < 0.05 and pss.monitor.psi(r[:100], r[100:]) > 0.25


def test_sensor_operation_and_card(sensor, column, tmp_path):
    _, ops = column.split("2026-03-01")
    pred = sensor.predict(ops.process.iloc[:500])
    assert {"yhat", "lo", "hi", "inside"} <= set(pred.columns)
    for adapt in ["none", "bias", "retrain"]:
        run = pss.simulate_operation(sensor, ops.process, ops.lab, adapt=adapt)
        s = run.summary(ops.truth.C4_bottom, ops.truth.running)
        assert s["R2"] > 0.5
    card = sensor.card(purpose="test", owner="me")
    assert "monitoring" in card.check()
    reg = pss.ModelRegistry(tmp_path / "reg")
    v = reg.register(sensor, card)
    reg.promote("C4", v)
    assert reg.load("C4").name == "C4"
    path = pss.deploy.save(sensor, tmp_path / "c4.joblib")
    runner = pss.deploy.OnlineRunner(pss.deploy.load(path))
    for t, row in ops.process[INPUTS].iloc[:30].iterrows():
        out = runner.step(t, row.to_dict())
    assert np.isfinite(out["yhat"])
    runner.lab(ops.process.index[20], 2.0)
    assert runner.bias.bias != 0


def test_adaptation_primitives():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 2))
    y = X @ [1.0, -1.0] + 0.5
    rls = pss.adapt.RLSRegressor(0.98).fit(X[:50], y[:50])
    rls.partial_fit(X[50:], y[50:] + 1.0)
    assert abs(rls.predict(X[-5:]) - (y[-5:] + 1)).mean() < 0.1
    pol = pss.adapt.RetrainPolicy(min_alarms=2, window=3, cooldown=0, min_new=0)
    assert not pol.update(True, 5) and pol.update(True, 5)


def test_constrained_rls_blending():
    from pysoftsensor import estimation as es
    d = pss.datasets.make_blending(n=300)
    Phi, y = es.blending_regression(d.x, d[[f"q{i}" for i in range(1, 6)]])
    nom = pss.datasets.BLENDING_NOMINAL
    est = es.ConstrainedRLS(nom, forgetting=0.97, P0=10, lb=0.8 * nom, ub=1.2 * nom).run(Phi, y)
    assert np.all(est.to_numpy()[1:] >= 0.8 * nom - 1e-6)
    assert np.all(est.to_numpy()[1:] <= 1.2 * nom + 1e-6)
    U = d[[f"u{i}" for i in range(1, 6)]].to_numpy()
    assert np.mean(np.abs(est.to_numpy()[100:] / U[100:] - 1)) < 0.2


def test_projection_equality():
    from pysoftsensor import estimation as es
    x = es.project(np.array([2.0, 2.0]), np.eye(2), A_eq=np.ones((1, 2)), b_eq=[1.0])
    assert abs(x.sum() - 1) < 1e-8 and abs(x[0] - x[1]) < 1e-6


def test_harris_index():
    rng = np.random.default_rng(0)
    white = rng.normal(size=500)
    ar = np.zeros(500)
    for k in range(1, 500):
        ar[k] = 0.9 * ar[k - 1] + rng.normal()
    assert pss.validate.harris_index(white)["eta"] < 0.1
    assert pss.validate.harris_index(ar)["eta"] > 0.6


def test_segmentation_and_ols():
    x = np.r_[np.zeros(100), np.ones(100) * 3, np.zeros(100)] + np.random.default_rng(1).normal(0, 0.1, 300)
    lab = pss.prep.segment_timeseries(x, n_segments=3, min_length=10)
    assert len(np.unique(lab)) == 3
    X = pd.DataFrame(np.random.default_rng(2).normal(size=(200, 3)), columns=list("abc"))
    y = 2 * X.b + 0.1 * X.a
    assert pss.select.ols_ranking(X, y).index[0] == "b"


def test_furnace_and_line():
    f = pss.datasets.make_furnace(days=30)
    assert {"Q_fuel", "T_in", "O2"} <= set(f.process.columns)
    L = pss.datasets.make_assembly_line(n_products=50)
    assert len(L["records"]) == 50 * len(L["stations"])


def test_smote_and_borderline():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (200, 2)), rng.normal(2, 1, (20, 2))]
    y = np.r_[np.zeros(200, int), np.ones(20, int)]
    Xr, yr, syn = pss.prep.smote(X, y)
    assert (yr == 1).sum() == 200 and syn.sum() == 180
    Xb, yb, sb, g = pss.prep.borderline_smote(X, y, return_groups=True)
    assert (yb == 1).sum() == 200 and set(g[y == 1]) <= {"safe", "danger", "noise"}


def test_machine_states_cv():
    from sklearn.tree import DecisionTreeClassifier
    d = pss.datasets.make_machine_states()
    assert d["features"].shape == (2299, 15)
    r = pss.validate.oversampled_cv(DecisionTreeClassifier(max_depth=4, random_state=0),
                                    d["features"], d["labels"], pss.prep.borderline_smote,
                                    n_splits=3, scheme="inside")
    assert 0 < r["macro_recall"] <= 1 and r["confusion"].to_numpy().sum() == 2299


def test_shapley_linear_matches_contributions():
    from sklearn.linear_model import LinearRegression
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    yv = X @ [1.0, -2.0, 0.5] + 0.1 * rng.normal(size=100)
    m = LinearRegression().fit(X, yv)
    sv = pss.explain.shapley_values(m, X.iloc[:5], X)
    lc = pss.explain.linear_contributions(m, X.iloc[:5], X)
    assert np.allclose(sv[list("abc")].to_numpy(), lc.to_numpy(), atol=1e-8)
    assert np.allclose(sv[list("abc")].sum(axis=1) + sv["base"], m.predict(X.iloc[:5]))


def test_model_board():
    b = pss.validate.ModelBoard(n_request=3).register("good", 1.0).register("bad", 1.0)
    req = [b.add("bad", i, 2.0, 0.0) for i in range(3)]
    for i in range(3):
        b.add("good", i, 0.1, 0.0)
    assert req == [False, False, True]
    assert b.ranking().index[0] == "bad"


def test_stability_selection_finds_informative_inputs():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 6)), columns=list("abcdef"))
    y = 2 * X.a - 1.5 * X.b + rng.normal(0, 0.5, 300)
    freq = pss.select.stability_selection(X, y, n_resamples=40)
    assert freq["a"] > 0.9 and freq["b"] > 0.9
    assert freq.index[:2].tolist() == ["a", "b"] or set(freq.index[:2]) == {"a", "b"}


def test_placement_regimes_and_failures():
    rng = np.random.default_rng(0)
    Z = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    Z["d"] = Z.a + 0.1 * rng.normal(size=500)
    Z["t"] = Z.a + 0.5 * Z.b + 0.1 * rng.normal(size=500)
    cov = Z.cov()
    single = pss.select.greedy_sensor_placement(cov, "t", 2)
    assert single.sensor.iloc[0] in ("a", "d")
    robust = pss.select.greedy_sensor_placement(cov, "t", 3, tolerate_failures=1)
    assert {"a", "d"} <= set(robust.sensor)          # redundancy for the dominant effect
    two = pss.select.greedy_sensor_placement({"r1": cov, "r2": cov}, "t", 2, criterion="max")
    assert 0 < two.explained.iloc[-1] < 1
    v = pss.select.conditional_variance(cov, "t", ["a", "b"])
    assert v < cov.loc["t", "t"]


def test_pareto_sensor_placement():
    import numpy as np
    import pandas as pd

    import pysoftsensor as pss

    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 3))
    X = pd.DataFrame({"a": z[:, 0], "a2": z[:, 0] + 0.1 * rng.normal(size=500), "b": z[:, 1],
                      "t": z[:, 0] + z[:, 1]})
    sets = pss.select.pareto_sensor_placement(X.cov(), "t", noise=0.01, cost={"a": 1, "a2": 1, "b": 3})
    assert len(sets) == 7 and sets.pareto.any()
    best = sets[sets.sensors == "a, b"].iloc[0]
    assert best.unexplained < 0.05 and best.pareto
