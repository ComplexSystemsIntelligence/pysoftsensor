"""Data reconciliation and gross error detection.

Measurements of flows, compositions and energies rarely satisfy the balance equations they
should obey.  Data reconciliation adjusts them – as little as their accuracy allows – so that
the balances close; the size of the adjustments, compared with the measurement uncertainty,
reveals gross errors (biased or failed instruments).

For linear constraints ``A x = b`` and measurement covariance Σ the weighted least-squares
solution is

    x̂ = x − Σ Aᵀ (A Σ Aᵀ)⁻¹ (A x − b),

the constraint residual r = A x − b has covariance V = A Σ Aᵀ, the *global test* statistic
rᵀ V⁻¹ r follows a χ² distribution with rank(A) degrees of freedom, and the *measurement test*
compares each adjustment with its standard deviation (Narasimhan & Jordache, 2000).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["ReconciliationResult", "reconcile", "DataReconciler", "unit_balance_matrix"]


@dataclass
class ReconciliationResult:
    """Result of one reconciliation."""

    x: pd.Series            #: measured values
    x_hat: pd.Series        #: reconciled values
    adjustment: pd.Series  #: x_hat − x
    z: pd.Series            #: measurement test statistic (adjustment / its std. dev.)
    chi2: float             #: global test statistic
    dof: int                #: degrees of freedom
    p_value: float          #: p-value of the global test
    alpha: float = 0.05

    @property
    def gross_error(self) -> bool:
        """True when the global test rejects the hypothesis of random errors only."""
        return self.p_value < self.alpha

    @property
    def suspect(self) -> str:
        """The measurement with the largest standardised adjustment."""
        return str(self.z.abs().idxmax())

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"measured": self.x, "reconciled": self.x_hat,
                             "adjustment": self.adjustment, "z": self.z}).round(4)


def unit_balance_matrix(streams, units: dict) -> pd.DataFrame:
    """Incidence matrix from ``{unit: (inlet streams, outlet streams)}``: +1 in, −1 out."""
    A = pd.DataFrame(0.0, index=list(units), columns=list(streams))
    for u, (ins, outs) in units.items():
        A.loc[u, list(ins)] = 1.0
        A.loc[u, list(outs)] = -1.0
    return A


def reconcile(x, sigma, A, b=None, names=None, alpha: float = 0.05) -> ReconciliationResult:
    """Linear data reconciliation with the global and measurement tests.

    Parameters
    ----------
    x : array-like
        Measured values.
    sigma : array-like
        Standard deviations of the measurements (independent errors).
    A : array-like or DataFrame
        Constraint matrix (rows: balances, columns: measurements).
    b : array-like, optional
        Right-hand side (default zero).
    """
    if isinstance(A, pd.DataFrame):
        names = names or list(A.columns)
        A = A.to_numpy(float)
    x = np.asarray(x, float)
    names = names or [f"x{i}" for i in range(len(x))]
    S = np.diag(np.asarray(sigma, float) ** 2)
    b = np.zeros(A.shape[0]) if b is None else np.asarray(b, float)
    r = A @ x - b
    V = A @ S @ A.T
    Vi = np.linalg.pinv(V)
    adj = -S @ A.T @ Vi @ r
    cov_adj = S @ A.T @ Vi @ A @ S
    sd_adj = np.sqrt(np.clip(np.diag(cov_adj), 1e-300, None))
    chi2 = float(r @ Vi @ r)
    dof = int(np.linalg.matrix_rank(A))
    p = float(stats.chi2.sf(chi2, dof))
    s = lambda v: pd.Series(v, index=names)  # noqa: E731
    z = np.where(np.diag(cov_adj) > 1e-20, adj / sd_adj, 0.0)
    return ReconciliationResult(s(x), s(x + adj), s(adj), s(z), chi2, dof, p, alpha)


class DataReconciler:
    """Reconcile a time series of measurements row by row and run gross error detection.

    Parameters
    ----------
    A : DataFrame
        Constraint matrix with measurement names as columns.
    sigma : dict or Series
        Standard deviation of each measurement.
    alpha : float
        Significance level of the global test.
    """

    def __init__(self, A: pd.DataFrame, sigma, alpha: float = 0.05):
        self.A = A
        self.sigma = pd.Series(sigma)[A.columns]
        self.alpha = alpha

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reconciled values (same shape as ``df[A.columns]``)."""
        rows = [reconcile(r.to_numpy(), self.sigma, self.A, alpha=self.alpha).x_hat
                for _, r in df[self.A.columns].iterrows()]
        return pd.DataFrame(rows, index=df.index)

    def tests(self, df: pd.DataFrame) -> pd.DataFrame:
        """Global test p-value, the gross-error flag and the most suspect measurement per row."""
        out = []
        for t, r in df[self.A.columns].iterrows():
            res = reconcile(r.to_numpy(), self.sigma, self.A, alpha=self.alpha)
            out.append((t, res.chi2, res.p_value, res.gross_error, res.suspect))
        return pd.DataFrame(out, columns=["time", "chi2", "p_value", "gross_error",
                                          "suspect"]).set_index("time")

    def serial_elimination(self, x, max_remove: int = 2):
        """Remove suspect measurements one by one until the global test passes.

        A removed measurement is treated as unmeasured: its column is projected out of the
        constraints, and it is estimated from the remaining balances when observable.
        Returns the list of removed measurements and the final result.
        """
        x = pd.Series(x, index=self.A.columns, dtype=float)
        removed = []
        A = self.A.copy()
        while True:
            keep = [c for c in A.columns if c not in removed]
            if removed:
                # project the unmeasured variables out: rows of N where N·A_u = 0
                Au = A[removed].to_numpy()
                u, s, vt = np.linalg.svd(Au.T)
                rank = int((s > 1e-10).sum())
                N = vt[rank:]
                Ar = pd.DataFrame(N @ A[keep].to_numpy(), columns=keep)
            else:
                Ar = A[keep]
            if Ar.shape[0] == 0:
                break
            res = reconcile(x[keep].to_numpy(), self.sigma[keep], Ar, alpha=self.alpha)
            if not res.gross_error or len(removed) >= max_remove:
                return removed, res
            removed.append(res.suspect)
        return removed, None
