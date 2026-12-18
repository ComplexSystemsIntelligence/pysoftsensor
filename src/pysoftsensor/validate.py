"""Validation of soft sensors: time-aware splitting, industrial metrics, prediction intervals
and the evaluation of online analysers against laboratory results.

Random K-fold cross-validation is optimistic for process data: neighbouring samples are
correlated and slow drifts make the future different from the past.  The splitters here keep
time order and leave a gap between training and test data.  The metrics go beyond RMSE: bias,
the share of estimates within the laboratory tolerance and the agreement in the direction of
changes are what operators notice first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone

__all__ = ["oversampled_cv", "reproducibility_limit", "ModelBoard", "BlockedTimeSplit", "metrics", "cross_validate", "cross_val_predictions", "SplitConformal",
           "RollingConformal", "AnalyserReport", "analyser_check", "harris_index", "rolling_harris_index", "imr_chart", "validation_triangle"]


class BlockedTimeSplit:
    """Time-ordered splitter with a gap.

    ``mode='forward'``: expanding training window, the next block is the test set (forward
    chaining).  ``mode='blocked'``: K contiguous blocks; each serves once as the test set, the
    others (minus ``gap`` samples on both sides) as training data – uses all data for testing
    but trains partly on the future, so it suits stationary periods only.
    """

    def __init__(self, n_splits: int = 5, gap: int = 0, mode: str = "forward",
                 min_train: int | None = None):
        self.n_splits = n_splits
        self.gap = gap
        self.mode = mode
        self.min_train = min_train

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n = len(X)
        idx = np.arange(n)
        if self.mode == "forward":
            k = self.n_splits + 1
            size = n // k
            start = self.min_train or size
            step = max((n - start) // self.n_splits, 1)
            for i in range(self.n_splits):
                te0 = start + i * step
                te1 = n if i == self.n_splits - 1 else te0 + step
                tr = idx[:max(te0 - self.gap, 1)]
                yield tr, idx[te0:te1]
        elif self.mode == "blocked":
            edges = np.linspace(0, n, self.n_splits + 1).astype(int)
            for i in range(self.n_splits):
                a, b = edges[i], edges[i + 1]
                te = idx[a:b]
                tr = np.r_[idx[:max(a - self.gap, 0)], idx[min(b + self.gap, n):]]
                yield tr, te
        else:
            raise ValueError("mode must be 'forward' or 'blocked'")


def metrics(y, yhat, tol: float | None = None) -> dict:
    """Industrial accuracy indicators of a soft sensor.

    Returns RMSE, MAE, bias (mean of yhat − y), R², the correlation, the largest absolute
    error, the share of estimates within ``±tol`` (when given) and the *trend agreement*:
    the share of consecutive changes whose direction the estimate gets right.
    """
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    ok = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[ok], yhat[ok]
    e = yhat - y
    out = {
        "n": int(len(y)),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
        "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)) if len(y) > 1 else np.nan,
        "corr": float(np.corrcoef(y, yhat)[0, 1]) if len(y) > 2 else np.nan,
        "max_abs": float(np.max(np.abs(e))) if len(e) else np.nan,
    }
    if tol is not None:
        out["within_tol"] = float(np.mean(np.abs(e) <= tol))
    dy, dh = np.diff(y), np.diff(yhat)
    big = np.abs(dy) > (np.std(dy) * 0.25 if len(dy) else 0)
    out["trend"] = float(np.mean(np.sign(dy[big]) == np.sign(dh[big]))) if big.any() else np.nan
    return out


def cross_validate(estimator, X, y, cv=None, tol: float | None = None) -> pd.DataFrame:
    """Fit and score ``estimator`` on every split; returns one row of :func:`metrics` per fold."""
    cv = cv or BlockedTimeSplit(5)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(np.asarray(y, float))
    rows = []
    for i, (tr, te) in enumerate(cv.split(X)):
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        r = metrics(y.iloc[te], m.predict(X.iloc[te]), tol)
        r["fold"] = i
        rows.append(r)
    return pd.DataFrame(rows).set_index("fold")


def cross_val_predictions(estimator, X, y, cv=None) -> np.ndarray:
    """Out-of-sample predictions of every split pooled into one vector (NaN where a sample was
    never in a test set, e.g. the first block of forward chaining).

    Pooled metrics are more stable than the average of per-fold metrics: a short test block
    with little variation can give a meaningless per-fold R².
    """
    cv = cv or BlockedTimeSplit(5)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(np.asarray(y, float))
    out = np.full(len(y), np.nan)
    for tr, te in cv.split(X):
        out[te] = clone(estimator).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    return out


class SplitConformal(RegressorMixin, BaseEstimator):
    """Split conformal prediction intervals for any regressor.

    The model is fitted on the first ``1 − calib_fraction`` of the (time-ordered) data, the
    absolute residuals of the last part give the empirical quantile q, and the interval is
    ``ŷ ± q``.  Under exchangeability the coverage is at least ``1 − alpha`` (Vovk et al.,
    2005); under drift it is not, which is what :class:`RollingConformal` addresses.
    """

    def __init__(self, estimator=None, alpha: float = 0.1, calib_fraction: float = 0.25,
                 refit: bool = True):
        self.estimator = estimator
        self.alpha = alpha
        self.calib_fraction = calib_fraction
        self.refit = refit

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y, float)
        n_cal = max(int(len(y) * self.calib_fraction), 5)
        cut = len(y) - n_cal
        self.estimator_ = clone(self.estimator).fit(X.iloc[:cut], y[:cut])
        r = np.abs(y[cut:] - self.estimator_.predict(X.iloc[cut:]))
        k = int(np.ceil((n_cal + 1) * (1 - self.alpha)))
        self.q_ = float(np.sort(r)[min(k, n_cal) - 1])
        self.calib_residuals_ = r
        if self.refit:
            self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_interval(self, X) -> pd.DataFrame:
        yh = self.predict(X)
        return pd.DataFrame({"yhat": yh, "lo": yh - self.q_, "hi": yh + self.q_},
                            index=getattr(X, "index", None))


class RollingConformal:
    """Prediction intervals from the most recent ``window`` laboratory residuals.

    Online, every new laboratory result adds a residual; the interval half-width is the
    (1 − alpha) quantile of the last ``window`` absolute residuals, so it widens automatically
    when the process drifts away from the model.
    """

    def __init__(self, alpha: float = 0.1, window: int = 30, initial=None):
        self.alpha = alpha
        self.window = window
        self.residuals = list(initial or [])

    def update(self, residual: float):
        self.residuals.append(abs(float(residual)))
        self.residuals = self.residuals[-self.window:]

    @property
    def q(self) -> float:
        r = np.sort(self.residuals)
        if len(r) == 0:
            return np.nan
        k = int(np.ceil((len(r) + 1) * (1 - self.alpha)))
        return float(r[min(k, len(r)) - 1])


@dataclass
class AnalyserReport:
    """Comparison of an online analyser with laboratory results."""

    pairs: pd.DataFrame
    bias: float
    sd: float
    t_stat: float
    p_value: float
    limits: tuple
    alarms: pd.DataFrame

    def summary(self) -> pd.Series:
        return pd.Series({"pairs": len(self.pairs), "bias": self.bias, "sd": self.sd,
                          "t": self.t_stat, "p_value": self.p_value,
                          "LCL": self.limits[0], "UCL": self.limits[1],
                          "alarms": int(self.alarms["alarm"].sum())}).round(4)


def analyser_check(analyser: pd.Series, lab: pd.DataFrame, tolerance: str = "20min",
                   n_ref: int = 40, ewma_lambda: float = 0.2, L: float = 3.0) -> AnalyserReport:
    """Statistical process control of an online analyser against laboratory results.

    Each laboratory sample is paired with the analyser reading closest to its sample time
    (within ``tolerance``).  The difference d = analyser − lab is monitored with an individuals
    chart and an EWMA chart whose limits are estimated from the first ``n_ref`` pairs; a t-test
    checks the bias over the reference period.  This is the approach of Kulcsár and Abonyi
    (2013) for the performance evaluation of on-line analysers.
    """
    a = analyser.dropna().sort_index()
    ls = lab.sort_values("sample_time")
    tol = pd.Timedelta(tolerance)
    left = pd.DataFrame({"time": pd.DatetimeIndex(ls["sample_time"]).as_unit("ns"),
                         "lab": ls["value"].to_numpy()})
    right = pd.DataFrame({"time": a.index.as_unit("ns"), "analyser": a.to_numpy()})
    pairs = pd.merge_asof(left, right, on="time", direction="nearest",
                          tolerance=tol).dropna()
    pairs["d"] = pairs["analyser"] - pairs["lab"]
    ref = pairs["d"].iloc[:n_ref]
    mu, sd = float(ref.mean()), float(ref.std(ddof=1))
    t_stat, p = stats.ttest_1samp(ref, 0.0)
    # moving-range estimate of sigma for the individuals chart
    sig = float(ref.diff().abs().mean() / 1.128) if len(ref) > 2 else sd
    lcl, ucl = mu - L * sig, mu + L * sig
    z = np.empty(len(pairs))
    zprev = mu
    for i, d in enumerate(pairs["d"].to_numpy()):
        zprev = ewma_lambda * d + (1 - ewma_lambda) * zprev
        z[i] = zprev
    w = L * sig * np.sqrt(ewma_lambda / (2 - ewma_lambda))
    pairs["ewma"] = z
    pairs["alarm_i"] = (pairs["d"] < lcl) | (pairs["d"] > ucl)
    pairs["alarm_ewma"] = (pairs["ewma"] < mu - w) | (pairs["ewma"] > mu + w)
    pairs["alarm"] = pairs["alarm_i"] | pairs["alarm_ewma"]
    alarms = pairs[["time", "d", "ewma", "alarm_i", "alarm_ewma", "alarm"]]
    return AnalyserReport(pairs, mu, sd, float(t_stat), float(p), (lcl, ucl), alarms)


# --------------------------------------------------------------------------------------------
# continuous validation: modified Harris index, I–MR charts, the validation triangle
# --------------------------------------------------------------------------------------------
def harris_index(residuals, order: int = 5) -> dict:
    """Modified Harris index of a residual sequence (Abonyi, Farsang, Kulcsár 2014).

    The residuals ``I_t`` between a reference (primary test method or analyser) and a soft
    sensor or analyser are predicted by an autoregressive model of order ``order``,
    ``F_{t+1} = f(I_t, …, I_{t−M})``, fitted by least squares.  With ``e_t = I_t − F_t`` the
    one-step prediction error,

        η = 1 − σ²_e / σ²_I .

    η ≈ 0: the residuals are unpredictable noise – the measurement system is as good as its
    noise allows.  η → 1: most of the residual variance is systematic (bias, drift,
    autocorrelated error) and could be removed by maintenance or adaptation.  The index adapts
    the minimum-variance benchmark of control performance assessment (Harris et al. 1999) to
    the monitoring of analysers and soft sensors.

    Returns η, the variances, the AR coefficients and the predictions.
    """
    r = np.asarray(pd.Series(residuals).dropna(), float)
    r0 = r                          # the mean (bias) counts as predictable, removable error
    M = order
    if len(r0) <= 3 * M:
        raise ValueError("too few residuals for the chosen order")
    A = np.column_stack([np.ones(len(r0) - M)] + [r0[M - i - 1:len(r0) - i - 1] for i in range(M)])
    target = r0[M:]
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    F = A @ coef
    e = target - F
    var_I = float(np.mean(target ** 2))         # mean square: bias counts as removable error
    var_e = float(np.var(e))
    return {"eta": 1.0 - var_e / var_I, "var_I": var_I, "var_e": var_e, "coef": coef,
            "prediction": F, "residual": target}


def rolling_harris_index(residuals: pd.Series, window: int = 60, order: int = 3,
                         step: int = 1) -> pd.Series:
    """Modified Harris index on a moving window of the residual sequence."""
    s = pd.Series(residuals).dropna()
    out = {}
    for k in range(window, len(s) + 1, step):
        out[s.index[k - 1]] = harris_index(s.iloc[k - window:k], order)["eta"]
    return pd.Series(out, name="eta")


def imr_chart(values, ref=None, L: float = 3.0) -> pd.DataFrame:
    """Individuals and moving-range chart as in ASTM D6299 (quality-control samples).

    ``ref`` gives the samples that set the limits (default: all).  σ is estimated as
    MR̄/1.128; the MR chart limit is 3.267·MR̄.  Returns the value, moving range, limits and
    the flags ``I_out`` and ``MR_out``.
    """
    v = pd.Series(values).astype(float)
    rv = v if ref is None else pd.Series(ref).astype(float)
    mr_ref = rv.diff().abs().dropna()
    center = rv.mean()
    mrbar = mr_ref.mean()
    sigma = mrbar / 1.128
    out = pd.DataFrame({"value": v, "MR": v.diff().abs()})
    out["center"], out["LCL"], out["UCL"] = center, center - L * sigma, center + L * sigma
    out["MR_UCL"] = 3.267 * mrbar
    out["I_out"] = (out.value < out.LCL) | (out.value > out.UCL)
    out["MR_out"] = out.MR > out.MR_UCL
    return out


def validation_triangle(analyser: pd.Series, sensor: pd.Series, lab: pd.DataFrame,
                        freq: str = "1D", tolerance: str = "15min", k: float = 3.0,
                        ref=None) -> pd.DataFrame:
    """Pairwise comparison of an online analyser, a soft sensor and the laboratory.

    The three measure the same quality.  Analyser and soft sensor are compared continuously
    (period means of their difference, ``freq``); each laboratory result is compared with both
    at its sampling time.  A difference is flagged when it leaves its reference behaviour by more
    than ``k`` robust standard deviations; the reference is the period ``ref`` (a slice of
    timestamps, e.g. ``slice("2026-05-01", "2026-05-31")``) or, by default, the whole record.  When two of the three agree and the third
    disagrees with both, the third is named the suspect – the simultaneous and indirect
    validation of analysers and soft sensors proposed by Abonyi et al. (2014).
    """
    a = analyser.dropna().sort_index()
    s = sensor.dropna().sort_index()
    both = pd.concat([a.rename("a"), s.reindex(a.index, method="nearest", tolerance=pd.Timedelta(tolerance)).rename("s")],
                     axis=1).dropna()
    d_as = (both.a - both.s).resample(freq).mean()
    L = lab.dropna(subset=["value"]).sort_values("sample_time")
    t = pd.DatetimeIndex(L.sample_time)
    a_at = a.reindex(t, method="nearest", tolerance=pd.Timedelta(tolerance)).to_numpy()
    s_at = s.reindex(t, method="nearest", tolerance=pd.Timedelta(tolerance)).to_numpy()
    d_la = pd.Series(L.value.to_numpy() - a_at, index=t).resample(freq).mean()
    d_ls = pd.Series(L.value.to_numpy() - s_at, index=t).resample(freq).mean()
    out = pd.DataFrame({"analyser-sensor": d_as, "lab-analyser": d_la, "lab-sensor": d_ls})

    def robust_sd(x):
        x = x.dropna()
        return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan

    base = out if ref is None else out.loc[ref]
    flags = pd.DataFrame({c: (out[c] - base[c].median()).abs() > k * robust_sd(base[c])
                          for c in out.columns})
    for c in out.columns:
        out[c + " flag"] = flags[c]
    fa, fl_a, fl_s = flags["analyser-sensor"], flags["lab-analyser"], flags["lab-sensor"]
    suspect = np.where(fa & fl_a & ~fl_s, "analyser",
                       np.where(fa & fl_s & ~fl_a, "soft sensor",
                                np.where(~fa & fl_a & fl_s, "laboratory", "")))
    out["suspect"] = suspect
    return out


# --------------------------------------------------------------------------- classification
def oversampled_cv(estimator, X, y, sampler=None, n_splits: int = 10, scheme: str = "inside",
                   random_state: int = 0) -> dict:
    """Stratified cross-validation of a classifier trained on oversampled data.

    ``scheme="inside"`` (correct): the minority classes are oversampled *within each training
    fold* and the model is scored on the untouched real samples of the test fold.
    ``scheme="before"`` (a common pitfall, shown for comparison): the whole data set is
    oversampled first and then split, so synthetic samples -- interpolated between real
    samples that may sit in the test fold -- appear in both training and test folds; scores
    are reported on all test samples and on the real ones only.
    ``scheme="none"``: no oversampling.

    ``sampler(X, y)`` must return ``X_res, y_res, synthetic`` (e.g.
    :func:`pysoftsensor.prep.borderline_smote`).  Returns a dict with the macro average
    precision and recall, the confusion matrix (real test samples) and the class labels.
    """
    from sklearn.base import clone
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold
    X = np.asarray(X, float)
    y = np.asarray(y)
    labels = np.unique(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    yt, yp, yt_all, yp_all = [], [], [], []
    if scheme == "before":
        Xa, ya, syn = sampler(X, y)
        for tr, te in cv.split(Xa, ya):
            m = clone(estimator).fit(Xa[tr], ya[tr])
            pr = m.predict(Xa[te])
            yt_all.append(ya[te])
            yp_all.append(pr)
            real = ~syn[te]
            yt.append(ya[te][real])
            yp.append(pr[real])
    else:
        for tr, te in cv.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if scheme == "inside":
                Xtr, ytr, _ = sampler(Xtr, ytr)
            m = clone(estimator).fit(Xtr, ytr)
            yt.append(y[te])
            yp.append(m.predict(X[te]))
    yt = np.concatenate(yt)
    yp = np.concatenate(yp)
    out = {"macro_precision": precision_score(yt, yp, labels=labels, average="macro", zero_division=0),
           "macro_recall": recall_score(yt, yp, labels=labels, average="macro", zero_division=0),
           "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
           "recall": pd.Series(recall_score(yt, yp, labels=labels, average=None, zero_division=0), index=labels),
           "confusion": pd.DataFrame(confusion_matrix(yt, yp, labels=labels), index=labels, columns=labels),
           "precision": pd.Series(precision_score(yt, yp, labels=labels, average=None, zero_division=0), index=labels),
           "labels": labels}
    if yt_all:
        ya_ = np.concatenate(yt_all)
        pa_ = np.concatenate(yp_all)
        out["macro_precision_with_synthetic"] = precision_score(ya_, pa_, labels=labels, average="macro",
                                                                zero_division=0)
    return out


# --------------------------------------------------------------------------- operation board
def reproducibility_limit(s_R: float) -> float:
    """Reproducibility limit R = 2.8 · s_R (ISO 5725-6): two results obtained in different
    laboratories differ by more than R with a probability of about 5 %."""
    return 2.8 * float(s_R)


class ModelBoard:
    """Ranking of deployed soft sensor models by their agreement with the reference method.

    Every model is judged against the reproducibility limit ``R`` of the reference measurement
    of its target (after Hanzelik et al., 2022): an estimate whose deviation from a new
    reference result exceeds ``R`` is an *indication*.  The board ranks the models by the
    share of indications among recent reference results (the overshoot), worst first, and
    raises a validation request for a model when its count of indications since its last
    validation reaches ``n_request``.

    Use :meth:`add` for every new reference result, :meth:`ranking` for the board and
    :meth:`validated` after a model has been checked or recalibrated.
    """

    def __init__(self, n_request: int = 10, window: int = 50):
        self.n_request = n_request
        self.window = window
        self.limits = {}
        self.records = []
        self._since = {}

    def register(self, name: str, R: float):
        self.limits[name] = float(R)
        self._since[name] = 0
        return self

    def add(self, name: str, time, estimate: float, reference: float) -> bool:
        """Record one comparison; returns True if it raises a validation request."""
        dev = float(estimate) - float(reference)
        flag = abs(dev) > self.limits[name]
        self._since[name] += int(flag)
        request = self._since[name] >= self.n_request
        self.records.append({"model": name, "time": time, "deviation": dev, "indication": flag,
                             "request": request})
        if request:
            self._since[name] = 0
        return request

    def validated(self, name: str):
        self._since[name] = 0

    @property
    def log(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def ranking(self) -> pd.DataFrame:
        L = self.log
        rows = {}
        for name, g in L.groupby("model"):
            g = g.tail(self.window)
            rows[name] = {"R": self.limits[name], "results": len(g),
                          "overshoot [%]": 100 * g.indication.mean(),
                          "mean |deviation| / R": (g.deviation.abs() / self.limits[name]).mean(),
                          "pending indications": self._since[name],
                          "validation requests": int(L[L.model == name].request.sum())}
        return pd.DataFrame(rows).T.sort_values("overshoot [%]", ascending=False)
