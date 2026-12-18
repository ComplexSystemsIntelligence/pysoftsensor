"""Data preparation for soft sensors.

The steps that decide most of a soft sensor's quality happen before any model is fitted:
matching infrequent, delayed laboratory results with the right slice of the process history,
estimating transport delays, removing spikes and frozen values, recognising steady states and
operating regimes.  The functions here work on time-indexed :class:`pandas.DataFrame` objects
(the historian) and on laboratory tables with ``sample_time``, ``result_time`` and ``value``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

__all__ = ["smote", "borderline_smote", "band_powers", "segment_timeseries", "hampel", "clean_spikes", "flatline", "range_check", "quality_report",
           "steady_state", "estimate_delay", "align_lab", "lab_outliers",
           "pressure_compensate", "mixing_filter", "LagFeatures", "OperatingRegimes", "SNV", "MSC", "SavGol"]


# --------------------------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------------------------
def hampel(s: pd.Series, window: str | int = "1h", n_sigmas: float = 4.0):
    """Hampel identifier: flag points far from the rolling median.

    A point is an outlier when it deviates from the centred rolling median by more than
    ``n_sigmas`` times the scaled median absolute deviation (1.4826 · MAD, a robust estimate
    of the standard deviation for Gaussian noise).

    Returns
    -------
    filtered : Series
        The series with outliers replaced by the rolling median.
    mask : Series of bool
        True where a point was flagged.
    """
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median()
    scale = 1.4826 * mad
    floor = np.nanmedian(scale.to_numpy()) or 1e-12
    mask = (s - med).abs() > n_sigmas * np.maximum(scale, 0.1 * floor)
    return s.where(~mask, med), mask.fillna(False)


def clean_spikes(df: pd.DataFrame, window: str | int = "1h", n_sigmas: float = 4.0,
                 columns=None):
    """Apply :func:`hampel` column by column; returns the cleaned frame and the outlier mask."""
    columns = list(df.columns if columns is None else columns)
    out, masks = df.copy(), {}
    for c in columns:
        out[c], masks[c] = hampel(df[c], window, n_sigmas)
    return out, pd.DataFrame(masks, index=df.index)


def flatline(df: pd.DataFrame, min_duration: str = "2h", tol: float = 0.0) -> pd.DataFrame:
    """Flag frozen (flat-lined) values: runs where the signal changes by at most ``tol``.

    Real sensors are noisy; a value that does not change at all for hours usually means a
    communication loss, historian compression set too coarse, or a dead transmitter.
    """
    dt = pd.Timedelta(min_duration)
    out = {}
    for c in df.columns:
        x = df[c]
        same = x.diff().abs().le(tol) & x.notna()
        run_id = (~same).cumsum()
        start = x.index.to_series().groupby(run_id).transform("first")
        end = x.index.to_series().groupby(run_id).transform("last")
        out[c] = same.groupby(run_id).transform("any") & ((end - start) >= dt)
    return pd.DataFrame(out, index=df.index)


def range_check(df: pd.DataFrame, limits: dict) -> pd.DataFrame:
    """Flag values outside physically plausible limits, ``{tag: (low, high)}``."""
    out = pd.DataFrame(False, index=df.index, columns=df.columns)
    for c, (lo, hi) in limits.items():
        out[c] = (df[c] < lo) | (df[c] > hi)
    return out


def quality_report(df: pd.DataFrame, window: str = "1h", n_sigmas: float = 4.0,
                   flat: str = "2h") -> pd.DataFrame:
    """Share of missing, spiky and frozen samples per tag – a first look at a historian export."""
    num = df.select_dtypes("number")
    _, spikes = clean_spikes(num, window, n_sigmas)
    frozen = flatline(num, flat)
    return pd.DataFrame({
        "missing %": 100 * num.isna().mean(),
        "spikes %": 100 * spikes.mean(),
        "frozen %": 100 * frozen.mean(),
        "min": num.min(), "median": num.median(), "max": num.max(),
    }).round(3)


def steady_state(s: pd.Series, window: str = "2h", slope_tol: float | None = None,
                 std_tol: float | None = None) -> pd.Series:
    """Steady-state indicator from a rolling linear slope and rolling standard deviation.

    A window is steady when the absolute least-squares slope (units per hour) and the residual
    spread stay below the tolerances.  Default tolerances are the 25th percentile of the
    respective statistics over the record, i.e. the calmest quarter of the data.
    """
    t = (s.index - s.index[0]) / pd.Timedelta(hours=1)
    ts = pd.Series(np.asarray(t, float), index=s.index)
    roll = s.rolling(window, min_periods=3)
    cov = (s * ts).rolling(window, min_periods=3).mean() - roll.mean() * ts.rolling(window, min_periods=3).mean()
    var = (ts ** 2).rolling(window, min_periods=3).mean() - ts.rolling(window, min_periods=3).mean() ** 2
    slope = (cov / var.replace(0, np.nan)).abs()
    sd = roll.std()
    slope_tol = slope.quantile(0.25) if slope_tol is None else slope_tol
    std_tol = sd.quantile(0.25) if std_tol is None else std_tol
    return ((slope <= slope_tol) & (sd <= std_tol)).rename("steady")


# --------------------------------------------------------------------------------------------
# delays and alignment
# --------------------------------------------------------------------------------------------
def estimate_delay(x: pd.Series, y: pd.Series, max_lag: str = "3h", step: str | None = None):
    """Estimate the dead time from ``x`` to ``y`` by cross-correlation of the differenced signals.

    Both series are resampled to a common grid (``step``, default: the sampling interval of
    ``x``) and differenced, so slow trends do not dominate the correlation.

    Returns
    -------
    lag : Timedelta
        The lag with the largest absolute correlation (``y`` follows ``x`` by ``lag``).
    curve : Series
        Correlation as a function of the lag (in minutes).
    """
    step = pd.Timedelta(step) if step else pd.Series(x.index).diff().median()
    xs = x.resample(step).mean().interpolate(limit=3).diff()
    ys = y.resample(step).mean().interpolate(limit=3).diff()
    n = int(pd.Timedelta(max_lag) / step)
    corr = {}
    for k in range(0, n + 1):
        c = xs.corr(ys.shift(-k))
        corr[k * step / pd.Timedelta(minutes=1)] = c
    curve = pd.Series(corr, name="correlation")
    curve.index.name = "lag [min]"
    best = curve.abs().idxmax()
    return pd.Timedelta(minutes=float(best)), curve


def align_lab(process: pd.DataFrame, lab: pd.DataFrame, window: str = "30min",
              stat: str = "mean", delays: dict | None = None, inputs=None,
              time_col: str = "sample_time", value_col: str = "value",
              keep=("sample_time", "result_time")) -> pd.DataFrame:
    """Build the soft sensor training table: one row per laboratory sample.

    For every laboratory sample taken at time *t*, each input tag is summarised over the window
    ``(t − d − window, t − d]`` where *d* is the tag's transport delay (``delays``, default 0).
    Using the process history *before* the sample time is essential: the model must not see
    information that would not exist when it runs online.

    Parameters
    ----------
    process : DataFrame
        Historian data (time index).
    lab : DataFrame
        Laboratory results with ``time_col`` and ``value_col``.
    window : str
        Length of the averaging window.
    stat : {'mean', 'median', 'last'}
        Window statistic.
    delays : dict, optional
        ``{tag: '20min', ...}`` transport delay per tag.
    inputs : list, optional
        Tags to use (default: all numeric columns).

    Returns
    -------
    DataFrame
        Inputs, the target column ``y`` and the kept time columns; rows with missing inputs
        are dropped.
    """
    inputs = list(process.select_dtypes("number").columns if inputs is None else inputs)
    delays = {k: pd.Timedelta(v) for k, v in (delays or {}).items()}
    w = pd.Timedelta(window)
    proc = process[inputs].sort_index()
    rows = []
    times = pd.DatetimeIndex(lab[time_col])
    tnum = np.asarray(proc.index, dtype="datetime64[ns]").astype("int64")
    vals = proc.to_numpy(float)
    for t in times:
        row = {}
        for j, c in enumerate(inputs):
            d = delays.get(c, pd.Timedelta(0))
            hi = np.datetime64(t - d, "ns").astype("int64")
            lo = np.datetime64(t - d - w, "ns").astype("int64")
            a, b = np.searchsorted(tnum, lo, "right"), np.searchsorted(tnum, hi, "right")
            seg = vals[a:b, j]
            seg = seg[~np.isnan(seg)]
            if len(seg) == 0:
                row[c] = np.nan
            elif stat == "median":
                row[c] = np.median(seg)
            elif stat == "last":
                row[c] = seg[-1]
            else:
                row[c] = seg.mean()
        rows.append(row)
    X = pd.DataFrame(rows, columns=inputs)
    X["y"] = lab[value_col].to_numpy()
    for k in keep:
        if k in lab:
            X[k] = lab[k].to_numpy()
    return X.dropna(subset=inputs + ["y"]).reset_index(drop=True)


def lab_outliers(lab: pd.DataFrame, value_col: str = "value", window: int = 9,
                 n_sigmas: float = 4.0) -> pd.Series:
    """Flag suspicious laboratory results with a Hampel identifier on the lab sequence."""
    s = lab[value_col].reset_index(drop=True)
    _, m = hampel(s, window, n_sigmas)
    return pd.Series(m.to_numpy(), index=lab.index, name="lab_outlier")


def pressure_compensate(T: pd.Series, P: pd.Series, slope: float, P0: float) -> pd.Series:
    """Pressure-compensated temperature ``T − slope·(P − P0)``.

    In distillation, a tray temperature reflects composition *at a given pressure*.  Removing
    the pressure effect with the slope of the boiling-point curve gives a feature that tracks
    composition alone – a classic example of a physically motivated input.
    """
    return (T - slope * (P - P0)).rename(f"{T.name}_pc")


def mixing_filter(u: pd.Series, tau, initial=None) -> pd.Series:
    """First-order (perfectly mixed tank) filter with a possibly time-varying time constant.

    y_k = y_{k−1} + Δt/τ_k · (u_k − y_{k−1}), with Δt and τ in hours.  Applied to the logarithm
    of an instantaneous polymer property, with τ = bed mass / production rate, it gives the
    property of the product leaving a fluidised-bed reactor (McAuley & MacGregor, 1991) – the
    mechanistic core of a hybrid soft sensor.
    """
    u = u.astype(float)
    tau = pd.Series(tau, index=u.index).astype(float) if not np.isscalar(tau) else pd.Series(
        float(tau), index=u.index)
    dt = np.r_[0.0, np.diff(np.asarray(u.index, dtype="datetime64[ns]").astype("int64")) / 3.6e12]
    uu, tt = u.to_numpy(), tau.to_numpy()
    y = np.empty(len(u))
    y[0] = uu[0] if initial is None else initial
    for k in range(1, len(u)):
        if np.isnan(uu[k]) or np.isnan(tt[k]) or tt[k] <= 0:
            y[k] = y[k - 1]
        else:
            y[k] = y[k - 1] + min(dt[k] / tt[k], 1.0) * (uu[k] - y[k - 1])
    return pd.Series(y, index=u.index, name=f"{u.name}_mixed")


# --------------------------------------------------------------------------------------------
# transformers
# --------------------------------------------------------------------------------------------
class LagFeatures(BaseEstimator, TransformerMixin):
    """Add lagged copies of the inputs (rows must be equidistant and in time order).

    ``lags=(0, 1, 2, 4)`` keeps the current value and appends values 1, 2 and 4 steps back –
    the input structure of a finite-impulse-response (FIR) or dynamic PLS model.
    """

    def __init__(self, lags=(0, 1, 2), dropna: bool = False):
        self.lags = lags
        self.dropna = dropna

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        self.feature_names_in_ = np.asarray(getattr(X, "columns", [f"x{i}" for i in range(self.n_features_in_)]))
        return self

    def transform(self, X):
        A = np.asarray(X, float)
        cols = []
        for L in self.lags:
            S = np.full_like(A, np.nan)
            S[L:] = A[:len(A) - L] if L else A
            cols.append(S)
        out = np.hstack(cols)
        if not self.dropna:
            # back-fill the first rows with the earliest available value
            first = np.argmax(~np.isnan(out), axis=0)
            for j in range(out.shape[1]):
                out[:first[j], j] = out[first[j], j]
        return out

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else input_features
        return np.array([f"{n}_lag{L}" for L in self.lags for n in names])


class OperatingRegimes(BaseEstimator, TransformerMixin):
    """Identify operating regimes with a Gaussian mixture model on scaled inputs.

    ``fit`` learns ``n_regimes`` clusters; ``predict`` returns the regime label, ``transform``
    the membership probabilities.  Labels are ordered by the mean of the first input so that
    they are reproducible between runs.
    """

    def __init__(self, n_regimes: int = 2, random_state: int = 0, covariance_type: str = "full"):
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.covariance_type = covariance_type

    def fit(self, X, y=None):
        A = np.asarray(X, float)
        self.scaler_ = StandardScaler().fit(A)
        Z = self.scaler_.transform(A)
        self.gmm_ = GaussianMixture(self.n_regimes, covariance_type=self.covariance_type,
                                    random_state=self.random_state, n_init=3).fit(Z)
        self.order_ = np.argsort(self.gmm_.means_[:, 0])
        return self

    def predict(self, X):
        raw = self.gmm_.predict(self.scaler_.transform(np.asarray(X, float)))
        remap = np.empty_like(self.order_)
        remap[self.order_] = np.arange(len(self.order_))
        return remap[raw]

    def transform(self, X):
        return self.gmm_.predict_proba(self.scaler_.transform(np.asarray(X, float)))[:, self.order_]


# --------------------------------------------------------------------------------------------
# spectral pre-processing
# --------------------------------------------------------------------------------------------
class SNV(BaseEstimator, TransformerMixin):
    """Standard normal variate: centre and scale every spectrum by its own mean and std.

    Removes additive baseline offsets and multiplicative scatter differences between samples
    (Barnes, Dhanoa & Lister, 1989).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        A = np.asarray(X, float)
        return (A - A.mean(axis=1, keepdims=True)) / (A.std(axis=1, keepdims=True) + 1e-12)


class MSC(BaseEstimator, TransformerMixin):
    """Multiplicative scatter correction against the mean spectrum of the training set.

    Each spectrum x is regressed on the reference r, x ≈ a + b·r, and corrected to (x − a)/b
    (Geladi, MacDougall & Martens, 1985).
    """

    def fit(self, X, y=None):
        self.ref_ = np.asarray(X, float).mean(axis=0)
        return self

    def transform(self, X):
        A = np.asarray(X, float)
        out = np.empty_like(A)
        R = np.c_[np.ones_like(self.ref_), self.ref_]
        for i, x in enumerate(A):
            a, b = np.linalg.lstsq(R, x, rcond=None)[0]
            out[i] = (x - a) / b
        return out


class SavGol(BaseEstimator, TransformerMixin):
    """Savitzky–Golay smoothing or derivative along the wavelength axis (Savitzky & Golay, 1964).

    ``deriv=1`` removes constant baselines, ``deriv=2`` also linear ones; the window length and
    polynomial order set the trade-off between noise suppression and band distortion.
    """

    def __init__(self, window: int = 11, polyorder: int = 2, deriv: int = 1):
        self.window = window
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from scipy.signal import savgol_filter
        return savgol_filter(np.asarray(X, float), self.window, self.polyorder,
                             deriv=self.deriv, axis=1)


def segment_timeseries(X, n_segments: int = 20, min_length: int = 24, cost: str = "mean"):
    """Bottom-up segmentation of a multivariate time series into homogeneous periods.

    Starts from segments of ``min_length`` samples and repeatedly merges the pair of
    neighbouring segments whose merger increases the total cost least, until ``n_segments``
    remain.  ``cost='mean'``: within-segment sum of squared deviations from the segment mean of
    the standardised variables (piecewise-constant fit); ``cost='linear'``: residual sum of
    squares of a linear regression of the first column on the others within the segment
    (piecewise-linear *models*, suited to selecting data for energy-targeting models).

    Returns an integer array of segment labels (0, 1, …) aligned with the rows of ``X``.
    The idea follows the time-series segmentation used for energy targeting by Abonyi et al.
    (2014), here with a simple and fast bottom-up search instead of fuzzy clustering.
    """
    Z = np.asarray(X, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    Z = (Z - np.nanmean(Z, 0)) / (np.nanstd(Z, 0) + 1e-12)
    Z = np.nan_to_num(Z)
    n = len(Z)
    bounds = list(range(0, n, min_length)) + [n]
    if bounds[-2] == n:
        bounds.pop(-2)
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    def seg_cost(a, b):
        Y = Z[a:b]
        if cost == "mean":
            return float(((Y - Y.mean(0)) ** 2).sum())
        A = np.column_stack([np.ones(len(Y)), Y[:, 1:]])
        coef, *_ = np.linalg.lstsq(A, Y[:, 0], rcond=None)
        return float(((Y[:, 0] - A @ coef) ** 2).sum())

    costs = [seg_cost(a, b) for a, b in segs]
    merge = [seg_cost(segs[i][0], segs[i + 1][1]) - costs[i] - costs[i + 1] for i in range(len(segs) - 1)]
    while len(segs) > n_segments and merge:
        i = int(np.argmin(merge))
        a, b = segs[i][0], segs[i + 1][1]
        segs[i:i + 2] = [(a, b)]
        costs[i:i + 2] = [seg_cost(a, b)]
        merge.pop(i)
        if i < len(merge):
            merge[i] = seg_cost(a, segs[i + 1][1]) - costs[i] - costs[i + 1]
        if i > 0:
            merge[i - 1] = seg_cost(segs[i - 1][0], b) - costs[i - 1] - costs[i]
    labels = np.empty(n, dtype=int)
    for k, (a, b) in enumerate(segs):
        labels[a:b] = k
    return labels


# --------------------------------------------------------------------------- imbalanced classes
def _interpolate(Xc, nn_idx, n_new, rng, seeds=None):
    """n_new synthetic samples on segments between seed samples and their minority neighbours."""
    seeds = np.arange(len(Xc)) if seeds is None else np.asarray(seeds)
    if n_new <= 0 or len(seeds) == 0:
        return np.empty((0, Xc.shape[1]))
    i = rng.choice(seeds, n_new)
    j = nn_idx[i, rng.integers(0, nn_idx.shape[1], n_new)]
    gap = rng.random((n_new, 1))
    return Xc[i] + gap * (Xc[j] - Xc[i])


def smote(X, y, k: int = 5, target=None, random_state: int = 0):
    """Synthetic Minority Oversampling Technique (Chawla et al., 2002).

    Every minority class is filled up to ``target`` samples (default: the size of the largest
    class).  A synthetic sample lies on the segment between a randomly chosen sample of the
    class and one of its ``k`` nearest neighbours *within the class*:
    x_new = x_i + gap · (x_nn − x_i), gap ~ U(0, 1).

    Returns ``X_res, y_res, synthetic`` (a boolean array marking the new samples).  Features
    should be on comparable scales, since neighbours are found by Euclidean distance.
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max() if target is None else target
    newX, newy = [X], [y]
    for c, n in zip(classes, counts):
        if n >= target or n < 2:
            continue
        Xc = X[y == c]
        kk = min(k, n - 1)
        nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
        S = _interpolate(Xc, nn, target - n, rng)
        newX.append(S)
        newy.append(np.full(len(S), c, dtype=y.dtype))
    Xr = np.vstack(newX)
    yr = np.concatenate(newy)
    synth = np.r_[np.zeros(len(X), bool), np.ones(len(Xr) - len(X), bool)]
    return Xr, yr, synth


def borderline_smote(X, y, k: int = 5, m: int = 10, target=None, random_state: int = 0,
                     return_groups: bool = False):
    """Borderline-SMOTE (Han, Wang and Mao, 2005; variant 1).

    For each minority sample, its ``m`` nearest neighbours in the *whole* data set decide its
    group: NOISE if all of them belong to other classes, DANGER (borderline) if at least half
    do, SAFE otherwise.  Synthetic samples are generated only from DANGER samples, towards
    their ``k`` nearest neighbours of the same class -- where the class boundary is and where
    a classifier needs more examples -- and never from samples that look like mislabelled
    noise.  Classes without DANGER samples fall back to ordinary SMOTE.

    Returns ``X_res, y_res, synthetic`` and, with ``return_groups``, a Series of the group of
    every original sample (``"safe"``, ``"danger"``, ``"noise"``, or ``"majority"``).
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max() if target is None else target
    nn_all = NearestNeighbors(n_neighbors=m + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    groups = np.array(["majority"] * len(X), dtype=object)
    newX, newy = [X], [y]
    for c, n in zip(classes, counts):
        if n >= target:
            continue
        idx = np.flatnonzero(y == c)
        other = (y[nn_all[idx]] != c).sum(axis=1)
        g = np.where(other == m, "noise", np.where(other >= m / 2, "danger", "safe"))
        groups[idx] = g
        if n < 2:
            continue
        Xc = X[idx]
        kk = min(k, n - 1)
        nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xc).kneighbors(Xc, return_distance=False)[:, 1:]
        seeds = np.flatnonzero(g == "danger")
        if len(seeds) == 0:
            seeds = np.flatnonzero(g != "noise")
        S = _interpolate(Xc, nn, target - n, rng, seeds)
        newX.append(S)
        newy.append(np.full(len(S), c, dtype=y.dtype))
    Xr = np.vstack(newX)
    yr = np.concatenate(newy)
    synth = np.r_[np.zeros(len(X), bool), np.ones(len(Xr) - len(X), bool)]
    if return_groups:
        return Xr, yr, synth, pd.Series(groups)
    return Xr, yr, synth


def band_powers(signal, fs: float, bands, nperseg: int | None = None) -> np.ndarray:
    """Average power spectral density of a signal in frequency bands (Welch's method).

    ``signal`` is a 1-D window or a 2-D array of windows (one per row); ``bands`` a list of
    ``(f_low, f_high)`` pairs in Hz.  Returns one row of band powers per window.
    """
    from scipy.signal import welch
    S = np.atleast_2d(np.asarray(signal, float))
    f, P = welch(S, fs=fs, nperseg=nperseg or min(S.shape[1], 64), axis=-1)
    return np.column_stack([P[:, (f >= lo) & (f < hi)].mean(axis=1) for lo, hi in bands])
