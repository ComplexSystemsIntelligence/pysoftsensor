"""The :class:`SoftSensor` object and the online replay of a soft sensor's life.

A soft sensor is more than a regression model.  It bundles

* the **input definition** – which tags, which window statistic, which transport delays, and
  any engineered features – applied identically in training and in operation;
* the **model** – any scikit-learn regressor;
* the **uncertainty** – a conformal prediction interval calibrated on the latest training data;
* the **applicability domain** – a PCA model of the training inputs;
* the **record** – training period, valid input ranges and validation metrics, from which the
  :class:`~pysoftsensor.lifecycle.SoftSensorCard` is produced.

:func:`simulate_operation` replays the historian through the sensor as if it were running in
the plant: estimates are produced on the process grid, laboratory results arrive with their
real delays, the residual is monitored on a control chart and the sensor adapts (bias update,
moving window or rule-based retraining).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone

from .lifecycle import SoftSensorCard
from .monitor import EWMA, ApplicabilityDomain
from .prep import align_lab
from .validate import RollingConformal, metrics

__all__ = ["SoftSensor", "simulate_operation", "OperationResult"]


class SoftSensor:
    """A soft sensor: input definition + model + uncertainty + applicability domain.

    Parameters
    ----------
    model : estimator
        Any scikit-learn regressor.
    inputs : list
        Input tags (after ``features`` has been applied).
    window : str
        Averaging window of the inputs (e.g. ``'30min'``).
    delays : dict, optional
        Transport delay per input, ``{'T_bottom': '15min'}``.
    features : callable, optional
        ``f(process) -> process`` adding engineered columns (applied in training and operation).
    alpha : float
        Miscoverage of the prediction interval (0.1 → 90 % interval).
    output_limits : tuple or 'auto', optional
        Clip the estimate to ``(low, high)``; ``'auto'`` uses the training range of the target
        widened by half its span on both sides.  A clipped estimate is a safeguard, not a
        measurement: the applicability-domain flag tells when it happens.
    calib_fraction : float
        Share of the newest training samples used to calibrate the interval.
    name, target, unit : str
        Descriptive fields used in the card.
    """

    def __init__(self, model, inputs, window: str = "30min", delays: dict | None = None,
                 features=None, alpha: float = 0.1, calib_fraction: float = 0.25,
                 ad_components=0.95, output_limits=None, name: str = "soft sensor",
                 target: str = "y", unit: str = ""):
        self.model = model
        self.inputs = list(inputs)
        self.window = window
        self.delays = dict(delays or {})
        self.features = features
        self.alpha = alpha
        self.calib_fraction = calib_fraction
        self.ad_components = ad_components
        self.output_limits = output_limits
        self.name = name
        self.target = target
        self.unit = unit

    # -- data -----------------------------------------------------------------------------------
    def _prep(self, process: pd.DataFrame) -> pd.DataFrame:
        return self.features(process) if self.features is not None else process

    def dataset(self, process: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
        """Training table: one row per laboratory sample (see :func:`~pysoftsensor.prep.align_lab`)."""
        return align_lab(self._prep(process), lab, window=self.window, delays=self.delays,
                         inputs=self.inputs)

    def features_frame(self, process: pd.DataFrame) -> pd.DataFrame:
        """The model inputs at every process time stamp, computed exactly as online."""
        p = self._prep(process)[self.inputs].sort_index()
        out = {}
        for c in self.inputs:
            r = p[c].rolling(self.window, min_periods=1).mean()
            d = pd.Timedelta(self.delays.get(c, 0))
            if d > pd.Timedelta(0):
                r = r.shift(freq=d).reindex(p.index, method="pad")
            out[c] = r
        return pd.DataFrame(out, index=p.index)

    # -- training -----------------------------------------------------------------------------
    def fit(self, process: pd.DataFrame | None = None, lab: pd.DataFrame | None = None,
            table: pd.DataFrame | None = None):
        """Fit on historian + laboratory data, or on a prepared ``table`` (inputs + ``y``)."""
        if table is None:
            table = self.dataset(process, lab)
        table = table.reset_index(drop=True)
        self.table_ = table
        X, y = table[self.inputs], table["y"].to_numpy(float)
        n_cal = max(int(len(y) * self.calib_fraction), 10)
        cut = len(y) - n_cal
        head = clone(self.model).fit(X.iloc[:cut], y[:cut])
        res = y[cut:] - head.predict(X.iloc[cut:])
        self.calib_residuals_ = res
        k = int(np.ceil((n_cal + 1) * (1 - self.alpha)))
        self.q_ = float(np.sort(np.abs(res))[min(k, n_cal) - 1])
        self.calib_metrics_ = metrics(y[cut:], y[cut:] - res)
        self.model_ = clone(self.model).fit(X, y)
        if self.output_limits == "auto":
            span = y.max() - y.min()
            self.limits_ = (float(y.min() - 0.5 * span), float(y.max() + 0.5 * span))
        else:
            self.limits_ = self.output_limits
        self.domain_ = ApplicabilityDomain(self.ad_components).fit(X)
        self.ranges_ = {c: (float(X[c].min()), float(X[c].max())) for c in self.inputs}
        ts = table["sample_time"] if "sample_time" in table else pd.Series(dtype="datetime64[ns]")
        self.period_ = (ts.min(), ts.max()) if len(ts) else (None, None)
        self.n_train_ = len(y)
        return self

    # -- operation ----------------------------------------------------------------------------
    def _raw(self, X) -> np.ndarray:
        y = np.asarray(self.model_.predict(X), float)
        lim = getattr(self, "limits_", None)
        return np.clip(y, *lim) if lim else y

    def predict_table(self, X: pd.DataFrame) -> np.ndarray:
        return self._raw(X[self.inputs])

    def predict(self, process: pd.DataFrame, interval: bool = True, domain: bool = True) -> pd.DataFrame:
        """Estimates on the process time grid with the interval and the applicability domain."""
        F = self.features_frame(process)
        ok = F.notna().all(axis=1)
        out = pd.DataFrame(index=F.index)
        out["yhat"] = np.nan
        out.loc[ok, "yhat"] = self._raw(F.loc[ok])
        if interval:
            out["lo"] = out["yhat"] - self.q_
            out["hi"] = out["yhat"] + self.q_
        if domain:
            s = self.domain_.score(F.loc[ok])
            out[["T2_ratio", "SPE_ratio"]] = np.nan
            out.loc[ok, ["T2_ratio", "SPE_ratio"]] = s[["T2_ratio", "SPE_ratio"]].to_numpy()
            out["inside"] = (out["T2_ratio"] <= 1) & (out["SPE_ratio"] <= 1)
        return out

    def card(self, **fields) -> SoftSensorCard:
        """The soft sensor card of the fitted sensor; ``fields`` fill the descriptive entries."""
        cm = {k: round(v, 4) if isinstance(v, float) else v for k, v in self.calib_metrics_.items()}
        c = SoftSensorCard(
            name=self.name, target=self.target, unit=self.unit, inputs=self.inputs,
            window=self.window, delays={k: str(v) for k, v in self.delays.items()},
            model=repr(self.model), n_train=self.n_train_,
            training_period=(str(self.period_[0]), str(self.period_[1])),
            validation={"calibration (newest data)": cm},
            interval={"alpha": self.alpha, "half_width": round(self.q_, 4)},
            valid_ranges={k: (round(a, 4), round(b, 4)) for k, (a, b) in self.ranges_.items()},
            applicability_domain={"components": self.domain_.k_,
                                  "T2_limit": round(float(self.domain_.t2_lim_), 3),
                                  "SPE_limit": round(float(self.domain_.spe_lim_), 3)},
        )
        for k, v in fields.items():
            setattr(c, k, v)
        return c

    def __repr__(self) -> str:  # pragma: no cover
        state = f"fitted on {self.n_train_} samples" if hasattr(self, "model_") else "not fitted"
        return f"SoftSensor('{self.name}', {len(self.inputs)} inputs, window={self.window}, {state})"


# --------------------------------------------------------------------------------------------
# online replay
# --------------------------------------------------------------------------------------------
@dataclass
class OperationResult:
    """Outcome of :func:`simulate_operation`."""

    timeline: pd.DataFrame
    labs: pd.DataFrame
    retrains: list = field(default_factory=list)
    sensor: SoftSensor | None = None

    def score(self, truth: pd.Series | None = None, tol: float | None = None,
              mask: pd.Series | None = None) -> dict:
        """Accuracy against the laboratory results, or against the true signal when given.

        ``mask`` (boolean series on the process grid) restricts the comparison, e.g. to the
        periods when the unit was running.
        """
        if truth is not None:
            t = truth.reindex(self.timeline.index)
            if mask is not None:
                t = t.where(mask.reindex(self.timeline.index).fillna(False).astype(bool))
            return metrics(t, self.timeline["yhat"], tol)
        lab = self.labs
        return metrics(lab["value"], lab["yhat_at_sample"], tol)

    def summary(self, truth: pd.Series | None = None, mask: pd.Series | None = None) -> pd.Series:
        s = pd.Series(self.score(truth, mask=mask))
        s["alarms"] = int(self.labs["alarm"].sum())
        s["retrains"] = len(self.retrains)
        s["outside_domain_%"] = 100 * float((~self.timeline["inside"]).mean()) \
            if "inside" in self.timeline else np.nan
        return s


def simulate_operation(sensor: SoftSensor, process: pd.DataFrame, lab: pd.DataFrame,
                       adapt: str = "bias", gain: float = 0.3, chart=None, policy=None,
                       window_labs: int = 120, reject_sigmas: float = 5.0,
                       interval_window: int = 30) -> OperationResult:
    """Replay a period of operation through a fitted soft sensor.

    Parameters
    ----------
    sensor : SoftSensor
        A fitted sensor (it is copied, the original is not modified).
    process, lab : DataFrame
        Historian and laboratory data of the operation period.
    adapt : {'none', 'bias', 'window', 'retrain'}
        Adaptation strategy: no adaptation; filtered bias update; moving-window refit after every
        laboratory result; bias update plus rule-based retraining (``policy``).
    gain : float
        Gain of the bias update.
    chart : control chart, optional
        Chart run on the residuals (default: EWMA, λ = 0.2, σ from the calibration residuals).
    policy : RetrainPolicy, optional
        Retraining rule for ``adapt='retrain'``.
    window_labs : int
        Number of newest laboratory samples used for moving-window and retraining fits.
    reject_sigmas : float
        An isolated laboratory result whose residual exceeds this many σ is treated as a gross
        error: recorded, but not used for adaptation.  Two consecutive large residuals of the
        same sign are accepted as a real shift.
    interval_window : int
        Number of recent residuals behind the rolling conformal interval.
    """
    from .adapt import RetrainPolicy

    s = copy.deepcopy(sensor)
    F = s.features_frame(process)
    ok = F.notna().all(axis=1)
    idx = F.index
    yraw = pd.Series(np.nan, index=idx)
    yraw[ok] = s._raw(F[ok])
    dom = s.domain_.score(F[ok])
    sigma = float(np.std(s.calib_residuals_)) or 1.0
    chart = chart or EWMA(lam=0.2, L=2.7, target=0.0)
    chart.fit(s.calib_residuals_)
    if adapt == "retrain":
        policy = policy or RetrainPolicy()
    conf = RollingConformal(s.alpha, interval_window, list(np.abs(s.calib_residuals_)))
    pool = s.table_[s.inputs + ["y", "sample_time"]].copy()
    labs = lab.dropna(subset=["value"]).sort_values("result_time").reset_index(drop=True)
    labs = labs[(labs["sample_time"] >= idx[0]) & (labs["result_time"] <= idx[-1])]
    bias = 0.0
    bias_steps, q_steps = [(idx[0], 0.0)], [(idx[0], s.q_)]
    ewma_state, n_seen = chart.mu_, 0
    rows, retrains = [], []
    prev_big = None
    pos_of = lambda t: max(int(idx.searchsorted(t, side="right")) - 1, 0)  # noqa: E731
    for _, r in labs.iterrows():
        ts, ta, y = r["sample_time"], r["result_time"], float(r["value"])
        k = pos_of(ts)
        yh_raw = yraw.iloc[k]
        b_at_sample = bias  # the bias in force when the sample was taken is unknown; use current
        if np.isnan(yh_raw):
            continue
        resid = y - (yh_raw + bias)
        # a large residual is a gross error only if it is isolated: when the previous result
        # was also large and of the same sign, the process (or the model) has shifted
        big = abs(resid) > reject_sigmas * sigma
        gross = big and not (prev_big is not None and np.sign(prev_big) == np.sign(resid))
        prev_big = resid if big else None
        alarm = False
        if not gross:
            ewma_state = chart.lam * resid + (1 - chart.lam) * ewma_state if hasattr(chart, "lam") else resid
            n_seen += 1
            lam = getattr(chart, "lam", 1.0)
            w = chart.L * chart.sigma_ * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * n_seen)))
            alarm = abs(ewma_state - chart.mu_) > w
            conf.update(resid)
            q_steps.append((ta, conf.q))
            row_x = F.iloc[k][s.inputs].to_dict()
            row_x.update(y=y, sample_time=ts)
            pool = pd.concat([pool, pd.DataFrame([row_x])], ignore_index=True)
        retrain = False
        if not gross and adapt in ("bias", "retrain"):
            bias += gain * (y - (yh_raw + bias))
            bias_steps.append((ta, bias))
        if not gross and adapt == "window":
            recent = pool.iloc[-window_labs:]
            s.model_ = clone(s.model).fit(recent[s.inputs], recent["y"])
            m = idx >= ta
            yraw[m & ok] = s._raw(F[m & ok])
        if not gross and adapt == "retrain":
            n_new = len(pool) - len(s.table_)
            if policy.update(alarm, n_new, ta):
                recent = pool.iloc[-window_labs:]
                s.model_ = clone(s.model).fit(recent[s.inputs], recent["y"])
                s.domain_ = ApplicabilityDomain(s.ad_components).fit(pool[s.inputs])
                m = idx >= ta
                yraw[m & ok] = s._raw(F[m & ok])
                dom.loc[dom.index >= ta] = s.domain_.score(F[m & ok]).to_numpy()
                bias = 0.0
                bias_steps.append((ta, 0.0))
                ewma_state, n_seen = chart.mu_, 0
                retrains.append(ta)
                retrain = True
        rows.append({"sample_time": ts, "result_time": ta, "value": y,
                     "yhat_at_sample": yh_raw + b_at_sample, "residual": resid,
                     "ewma": ewma_state, "alarm": bool(alarm), "gross_error": bool(gross),
                     "retrain": retrain, "bias_after": bias})
    bs = pd.Series(dict(bias_steps)).sort_index()
    bs = bs[~bs.index.duplicated(keep="last")]
    qs = pd.Series(dict(q_steps)).sort_index()
    qs = qs[~qs.index.duplicated(keep="last")]
    tl = pd.DataFrame(index=idx)
    tl["yhat_raw"] = yraw
    tl["bias"] = bs.reindex(idx, method="pad").fillna(0.0)
    tl["yhat"] = tl["yhat_raw"] + tl["bias"]
    q = qs.reindex(idx, method="pad").fillna(s.q_)
    tl["lo"], tl["hi"] = tl["yhat"] - q, tl["yhat"] + q
    tl[["T2_ratio", "SPE_ratio"]] = np.nan
    tl.loc[ok, ["T2_ratio", "SPE_ratio"]] = dom[["T2_ratio", "SPE_ratio"]].to_numpy()
    tl["inside"] = (tl["T2_ratio"] <= 1) & (tl["SPE_ratio"] <= 1)
    return OperationResult(tl, pd.DataFrame(rows), retrains, s)
