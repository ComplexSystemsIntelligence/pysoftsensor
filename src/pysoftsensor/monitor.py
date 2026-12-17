"""Monitoring a soft sensor in operation.

Two kinds of signals tell that a soft sensor should not be trusted:

* **input side** – the current inputs are outside the region the model was trained on
  (applicability domain, Hotelling T² and SPE of a PCA model), or their distribution has
  shifted (population stability index, Kolmogorov–Smirnov test);
* **output side** – the residuals against new laboratory results drift away from zero
  (Shewhart, EWMA and CUSUM charts).

Input-side signals are available at every time step, before any laboratory result arrives;
output-side signals confirm the problem and quantify it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

__all__ = ["ApplicabilityDomain", "Shewhart", "EWMA", "CUSUM", "psi", "drift_table"]


class ApplicabilityDomain:
    """PCA-based applicability domain: Hotelling T² and squared prediction error (SPE).

    Parameters
    ----------
    n_components : int or float
        Number of principal components, or the share of variance to keep (0–1).
    alpha : float
        Confidence level of the control limits.

    The T² limit uses the F distribution, the SPE limit the Jackson–Mudholkar approximation
    (Jackson & Mudholkar, 1979), or Box's g·χ² approximation when the residual eigenvalues are very
    uneven, as in classical multivariate statistical process control.
    """

    def __init__(self, n_components=0.95, alpha: float = 0.99):
        self.n_components = n_components
        self.alpha = alpha

    def fit(self, X):
        A = np.asarray(X, float)
        self.columns_ = list(getattr(X, "columns", range(A.shape[1])))
        self.scaler_ = StandardScaler().fit(A)
        Z = self.scaler_.transform(A)
        full = PCA().fit(Z)
        if isinstance(self.n_components, float) and self.n_components < 1:
            k = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), self.n_components) + 1)
        else:
            k = int(self.n_components)
        k = max(1, min(k, Z.shape[1]))
        self.pca_ = PCA(k).fit(Z)
        n = len(Z)
        self.k_ = k
        self.t2_lim_ = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(self.alpha, k, n - k)
        lam = full.explained_variance_[k:]
        if len(lam) and lam.sum() > 0:
            th1, th2, th3 = lam.sum(), (lam ** 2).sum(), (lam ** 3).sum()
            h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
            ca = stats.norm.ppf(self.alpha)
            if h0 > 0.05:   # Jackson–Mudholkar
                self.spe_lim_ = th1 * (ca * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1
                                       + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
            else:           # Box's g·chi² approximation, robust for very uneven eigenvalues
                g, h = th2 / th1, th1 ** 2 / th2
                self.spe_lim_ = g * stats.chi2.ppf(self.alpha, h)
        else:
            self.spe_lim_ = np.inf
        return self

    def score(self, X) -> pd.DataFrame:
        """T², SPE, their ratios to the limits and the ``inside`` flag for every row."""
        A = np.asarray(X, float)
        Z = self.scaler_.transform(A)
        T = self.pca_.transform(Z)
        t2 = np.sum(T ** 2 / self.pca_.explained_variance_, axis=1)
        E = Z - self.pca_.inverse_transform(T)
        spe = np.sum(E ** 2, axis=1)
        df = pd.DataFrame({"T2": t2, "SPE": spe, "T2_ratio": t2 / self.t2_lim_,
                           "SPE_ratio": spe / self.spe_lim_}, index=getattr(X, "index", None))
        df["inside"] = (df["T2_ratio"] <= 1) & (df["SPE_ratio"] <= 1)
        return df

    def contributions(self, X) -> pd.DataFrame:
        """SPE contribution of every input (squared residual of its scaled value)."""
        Z = self.scaler_.transform(np.asarray(X, float))
        E = Z - self.pca_.inverse_transform(self.pca_.transform(Z))
        return pd.DataFrame(E ** 2, columns=self.columns_, index=getattr(X, "index", None))


class _Chart:
    def fit(self, r):
        r = np.asarray(r, float)
        r = r[~np.isnan(r)]
        self.mu_ = float(np.mean(r)) if self.target is None else float(self.target)
        mr = np.abs(np.diff(r))
        self.sigma_ = float(self.sigma) if self.sigma is not None else float(
            np.mean(mr) / 1.128 if len(mr) else np.std(r))
        return self


class Shewhart(_Chart):
    """Individuals (Shewhart) chart with ±L·σ limits; σ from the average moving range."""

    def __init__(self, L: float = 3.0, target=None, sigma=None):
        self.L, self.target, self.sigma = L, target, sigma

    def run(self, r) -> pd.DataFrame:
        r = pd.Series(r, dtype=float)
        lo, hi = self.mu_ - self.L * self.sigma_, self.mu_ + self.L * self.sigma_
        return pd.DataFrame({"value": r, "stat": r, "lcl": lo, "ucl": hi,
                             "alarm": (r < lo) | (r > hi)})


class EWMA(_Chart):
    """Exponentially weighted moving average chart (Roberts, 1959).

    z_k = λ r_k + (1 − λ) z_{k−1}; the limits ±L σ √(λ/(2−λ) [1 − (1−λ)^{2k}]) approach their
    asymptotic value after a few samples.  Small λ (0.05–0.25) detects small persistent biases –
    exactly the typical failure of a soft sensor.
    """

    def __init__(self, lam: float = 0.2, L: float = 2.7, target=None, sigma=None):
        self.lam, self.L, self.target, self.sigma = lam, L, target, sigma

    def run(self, r) -> pd.DataFrame:
        r = pd.Series(r, dtype=float)
        z = np.empty(len(r))
        zp = self.mu_
        for i, v in enumerate(r.to_numpy()):
            if not np.isnan(v):
                zp = self.lam * v + (1 - self.lam) * zp
            z[i] = zp
        k = np.arange(1, len(r) + 1)
        w = self.L * self.sigma_ * np.sqrt(self.lam / (2 - self.lam) * (1 - (1 - self.lam) ** (2 * k)))
        return pd.DataFrame({"value": r, "stat": z, "lcl": self.mu_ - w, "ucl": self.mu_ + w,
                             "alarm": (z < self.mu_ - w) | (z > self.mu_ + w)}, index=r.index)


class CUSUM(_Chart):
    """Tabular CUSUM (Page, 1954) with reference value k·σ and decision interval h·σ."""

    def __init__(self, k: float = 0.5, h: float = 5.0, target=None, sigma=None):
        self.k, self.h, self.target, self.sigma = k, h, target, sigma

    def run(self, r) -> pd.DataFrame:
        r = pd.Series(r, dtype=float)
        sp = sn = 0.0
        up, dn = np.empty(len(r)), np.empty(len(r))
        K, H = self.k * self.sigma_, self.h * self.sigma_
        for i, v in enumerate(r.to_numpy()):
            if not np.isnan(v):
                sp = max(0.0, sp + v - self.mu_ - K)
                sn = max(0.0, sn - (v - self.mu_) - K)
            up[i], dn[i] = sp, sn
        return pd.DataFrame({"value": r, "C_plus": up, "C_minus": dn, "h": H,
                             "alarm": (up > H) | (dn > H)}, index=r.index)


def psi(ref, cur, bins: int = 10) -> float:
    """Population stability index between a reference and a current sample.

    PSI = Σ (p_cur − p_ref) ln(p_cur / p_ref) over quantile bins of the reference.  Common
    rules of thumb: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 large shift.
    """
    ref = np.asarray(ref, float)
    cur = np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(ref, edges)[0] / len(ref)
    pc = np.histogram(cur, edges)[0] / len(cur)
    pr, pc = np.clip(pr, 1e-4, None), np.clip(pc, 1e-4, None)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """PSI and Kolmogorov–Smirnov p-value for every common column."""
    rows = []
    for c in ref.columns.intersection(cur.columns):
        a, b = ref[c].dropna(), cur[c].dropna()
        rows.append((c, psi(a, b, bins), stats.ks_2samp(a, b).pvalue,
                     b.mean() - a.mean()))
    return pd.DataFrame(rows, columns=["input", "PSI", "KS_p", "mean_shift"]).set_index(
        "input").sort_values("PSI", ascending=False)
