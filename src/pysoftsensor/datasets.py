"""Simulated industrial datasets with known ground truth.

Real plant data are rarely shareable, and even when they are, nobody knows the *true* value of
the quality variable between two laboratory samples.  The simulators in this module generate
three running cases whose structure follows published industrial soft sensor applications, but
whose hidden truth (the quality variable at every time step, the planted faults and drifts) is
returned as well.  Every method can therefore be judged against the true answer.

* :func:`make_column` – **Pannon Column**, a debutanizer: butane (C4) content of the bottom
  product estimated from tray temperatures, pressure and flows.  Laboratory samples every eight
  hours with a delay, an online gas chromatograph with outages and drift, a closed temperature
  control loop, two operating modes, an unmeasured feed-quality drift and sensor faults.
* :func:`make_polymer` – **Pannon Polymer**, a gas-phase polyethylene reactor: melt index of
  the product during grade transitions; the target follows a semi-mechanistic structure
  (instantaneous kinetics plus residence-time mixing), so hybrid models can be tested.
* :func:`make_spectra` – **Pannon Spectra**: near-infrared-like spectra and process variables of
  a blending step, for spectral pre-processing, PLS calibration and data fusion.

All generators are deterministic for a given ``seed``.  :func:`load_debutanizer` and
:func:`load_sru` download the classic benchmark sets of Fortuna et al. (2007) from OpenML when
an internet connection is available.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["ProcessData", "make_column", "make_polymer", "make_spectra", "make_blending",
           "make_assembly_line", "make_furnace", "make_machine_states", "MACHINE_STATES", "BLENDING_NOMINAL", "ACTIVITY_NOMINAL",
           "STATION_ACTIVITIES",
           "load_debutanizer", "load_sru"]


@dataclass
class ProcessData:
    """Container of a simulated (or real) soft sensor case.

    Attributes
    ----------
    process : DataFrame
        Online process measurements indexed by time stamp (the historian).
    lab : DataFrame
        Laboratory results: ``sample_time``, ``result_time`` and ``value`` columns.
    analyser : DataFrame or None
        Online analyser readings indexed by the time the reading became available.
    truth : DataFrame or None
        The true quality variable (and hidden states) at every process time stamp.
    events : DataFrame
        Planted events (``start``, ``end``, ``kind``, ``description``).
    meta : dict
        Units, tag descriptions and generator settings.
    """

    process: pd.DataFrame
    lab: pd.DataFrame
    analyser: pd.DataFrame | None = None
    truth: pd.DataFrame | None = None
    events: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["start", "end", "kind", "description"]))
    meta: dict = field(default_factory=dict)

    @property
    def target(self) -> str:
        """Name of the quality variable."""
        return self.meta.get("target", "y")

    def tags(self) -> pd.DataFrame:
        """Tag list of the process measurements (name, unit, description)."""
        rows = [(k, *self.meta.get("tags", {}).get(k, ("", ""))) for k in self.process.columns]
        return pd.DataFrame(rows, columns=["tag", "unit", "description"]).set_index("tag")

    def split(self, at) -> tuple[ProcessData, ProcessData]:
        """Split into a development and an operation period at time ``at``."""
        at = pd.Timestamp(at)

        def cut(df, col=None, before=True):
            if df is None:
                return None
            key = df.index if col is None else df[col]
            return df[key < at] if before else df[key >= at]

        a = ProcessData(cut(self.process), cut(self.lab, "sample_time"), cut(self.analyser),
                        cut(self.truth), self.events, dict(self.meta))
        b = ProcessData(cut(self.process, before=False), cut(self.lab, "sample_time", False),
                        cut(self.analyser, before=False), cut(self.truth, before=False),
                        self.events, dict(self.meta))
        return a, b

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        p = self.process
        return (f"ProcessData('{self.meta.get('name', '')}', process={p.shape}, "
                f"{p.index[0]:%Y-%m-%d} … {p.index[-1]:%Y-%m-%d}, lab={len(self.lab)}, "
                f"target='{self.target}')")


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _ar1(rng, n, phi, sigma, mu=0.0, x0=None):
    x = np.empty(n)
    x[0] = mu if x0 is None else x0
    e = rng.normal(0.0, sigma, n)
    for k in range(1, n):
        x[k] = mu + phi * (x[k - 1] - mu) + e[k]
    return x


def _piecewise(rng, n, mean_len, levels_fn):
    """Piecewise-constant signal with exponentially distributed segment lengths."""
    out = np.empty(n)
    k = 0
    while k < n:
        L = max(1, int(rng.exponential(mean_len)))
        out[k:k + L] = levels_fn()
        k += L
    return out


def _lab_schedule(rng, index, hours, jitter_min, delay_h, miss_rate):
    """Laboratory sampling times on a fixed shift schedule with jitter and result delays."""
    days = pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D")
    st = []
    for d in days:
        for h in hours:
            t = d + pd.Timedelta(hours=h) + pd.Timedelta(minutes=float(rng.normal(0, jitter_min)))
            if index[0] + pd.Timedelta(hours=2) <= t <= index[-1]:
                st.append(t)
    st = pd.DatetimeIndex(st).round("s")
    keep = rng.random(len(st)) > miss_rate
    st = st[keep]
    delay = rng.uniform(delay_h[0], delay_h[1], len(st))
    rt = (st + pd.to_timedelta(delay, unit="h")).round("s")
    return st, rt


def _value_at(times, index, values):
    a = np.asarray(index, dtype="datetime64[ns]")
    b = np.asarray(pd.DatetimeIndex(times), dtype="datetime64[ns]")
    pos = np.clip(np.searchsorted(a, b, side="right") - 1, 0, len(index) - 1)
    return values[pos]


# --------------------------------------------------------------------------------------------
# Pannon Column – debutanizer
# --------------------------------------------------------------------------------------------
_COLUMN_TAGS = {
    "F_feed": ("t/h", "feed flow rate"),
    "T_feed": ("°C", "feed temperature"),
    "P_top": ("bar", "top (overhead) pressure"),
    "T_top": ("°C", "top temperature"),
    "F_reflux": ("t/h", "reflux flow rate"),
    "T_tray6": ("°C", "temperature of tray 6 (controlled)"),
    "T_tray12": ("°C", "temperature of tray 12"),
    "T_bottom": ("°C", "bottom temperature"),
    "Q_reb": ("MW", "reboiler duty (manipulated by the tray-6 temperature controller)"),
    "F_bottom": ("t/h", "bottom product flow rate"),
    "L_sump": ("%", "sump level"),
    "SP_tray6": ("°C", "set point of the tray-6 temperature controller"),
}


def make_column(days: int = 240, freq_min: int = 5, seed: int = 2026,
                start: str = "2026-01-01") -> ProcessData:
    """Pannon Column: a debutanizer with a butane soft sensor.

    The column separates a light-naphtha feed into LPG (C3/C4, overhead) and a stabilised
    gasoline (C5+, bottom).  The quality variable is the butane content of the bottom product,
    ``C4_bottom`` [mol %], measured in the laboratory three times a day and by an online gas
    chromatograph every 15 minutes.  A PI controller keeps the tray-6 temperature at its set
    point by manipulating the reboiler duty; because the temperature also depends on the
    unmeasured feed composition and on pressure, holding the temperature does not hold the
    quality – which is the reason for the soft sensor.

    Planted, documented in ``events``:

    * two operating modes (summer / winter gasoline specification) with different set points;
    * step changes of the unmeasured feed butane content every few days;
    * a slow, unmeasured change of the heavy-component content of the feed (crude switch) that
      shifts the temperature–composition relationship (concept drift);
    * reboiler fouling (efficiency loss) and a cleaning shutdown;
    * a drifting bottom thermocouple, frozen (flat-lined) historian values, spikes and gaps;
    * analyser outages and a calibration drift of the gas chromatograph;
    * gross errors in the laboratory data.

    Parameters
    ----------
    days : int
        Length of the record.
    freq_min : int
        Sampling interval of the historian in minutes.
    seed : int
        Random seed (the result is deterministic).
    start : str
        First time stamp.

    Returns
    -------
    ProcessData
    """
    rng = np.random.default_rng(seed)
    dt = freq_min / 60.0                                  # hours
    n = int(days * 24 / dt)
    idx = pd.date_range(start, periods=n, freq=f"{freq_min}min")
    t_d = np.arange(n) * dt / 24.0                       # time in days

    # --- disturbances ------------------------------------------------------------------------
    # feed rate: planned throughput levels + daily cycle + noise
    level = _piecewise(rng, n, 4 * 24 / dt, lambda: rng.choice([44.0, 48.0, 52.0, 55.0]))
    F = level + 1.2 * np.sin(2 * np.pi * t_d) + _ar1(rng, n, 0.98, 0.25)
    F = pd.Series(F).ewm(span=int(3 / dt)).mean().to_numpy()      # smooth throughput moves
    # unmeasured feed butane fraction: step changes (tank switches) + slow wander
    zf = _piecewise(rng, n, 3 * 24 / dt, lambda: rng.uniform(0.20, 0.32))
    zf = pd.Series(zf).ewm(span=int(2 / dt)).mean().to_numpy() + _ar1(rng, n, 0.995, 0.0015)
    # unmeasured heavy-component index (crude switch at ~45 % of the record, gradual)
    t_crude = 0.58 * days
    heavy = 0.3 / (1 + np.exp(-(t_d - t_crude) / 3.0)) + _ar1(rng, n, 0.999, 0.004)
    T_feed = 62 + 4 * np.sin(2 * np.pi * (t_d - 20) / 365) + _ar1(rng, n, 0.99, 0.15)
    # pressure: controlled, occasional set-point changes
    P_sp = _piecewise(rng, n, 10 * 24 / dt, lambda: rng.choice([10.2, 10.5, 10.8]))
    P = P_sp + _ar1(rng, n, 0.9, 0.03)
    # operating mode: winter spec (higher C4 allowed) – summer spec – winter spec
    t_summer, t_winter = 0.30 * days, 0.80 * days
    mode = np.where((t_d >= t_summer) & (t_d < t_winter), "summer", "winter")
    # reboiler fouling: efficiency decays, restored by cleaning
    t_clean = 0.66 * days
    age = np.where(t_d < t_clean, t_d, t_d - t_clean)
    eta = 1.0 - 0.0008 * age - 0.000004 * age ** 2

    # --- closed-loop simulation ----------------------------------------------------------------
    SP = np.where(mode == "summer", 101.0, 98.5) + 3.0 * (P_sp - 10.5)
    x = np.empty(n)
    Q = np.empty(n)
    T6 = np.empty(n)
    a = np.exp(-dt / 0.7)                                 # composition time constant 0.7 h
    dead = int(round(0.25 / dt))                          # 15 min transport delay
    Qnom = 9.0
    integ = 0.0
    x_prev = 2.0
    Q[0] = Qnom
    xss_hist = np.full(n, 2.0)
    shutdown = (t_d >= t_clean - 1.5) & (t_d < t_clean)
    for k in range(n):
        Qk = Q[k - 1] if k else Qnom
        s = eta[k] * Qk / (0.19 * F[k] * (0.6 + zf[k]))          # separation index
        xss = np.exp(0.55 + 5.5 * (zf[k] - 0.26) - 2.6 * (s - 1.0) + 0.35 * (F[k] / 50 - 1))
        xss_hist[k] = np.clip(xss, 0.05, 25.0)
        x_prev = a * x_prev + (1 - a) * xss_hist[max(0, k - dead)]
        x[k] = x_prev
        # bubble-point type relation (true, noise-free tray temperature)
        T6[k] = 99.5 + 3.1 * (P[k] - 10.5) - 2.9 * np.log(x[k]) + 9.0 * (zf[k] - 0.26) \
            + 2.2 * heavy[k]
        # PI controller on the measured tray temperature
        e = SP[k] - T6[k]
        integ += e * dt
        Q[k] = np.clip(Qnom + 0.45 * e + 0.35 * integ, 5.0, 14.0)
        if shutdown[k]:
            Q[k] = 5.0
            integ = 0.0

    lnx = np.log(x)
    T12 = 112.0 + 3.3 * (P - 10.5) - 4.4 * lnx + 3.0 * (zf - 0.26) + 1.4 * heavy
    Tb = 124.0 + 3.4 * (P - 10.5) - 5.3 * lnx - 1.5 * (zf - 0.26) + 0.6 * heavy
    Ttop = 53.0 + 2.8 * (P - 10.5) + 6.0 * (zf - 0.26) + _ar1(rng, n, 0.95, 0.12)
    reflux = 0.95 * F * (0.55 + 0.9 * zf) + _ar1(rng, n, 0.97, 0.3)
    Fb = F * (1 - zf) * (1 + x / 100) + _ar1(rng, n, 0.9, 0.25)
    level_s = 50 + _ar1(rng, n, 0.995, 0.4)

    proc = pd.DataFrame({
        "F_feed": F + rng.normal(0, 0.25, n),
        "T_feed": T_feed + rng.normal(0, 0.1, n),
        "P_top": P + rng.normal(0, 0.01, n),
        "T_top": Ttop + rng.normal(0, 0.08, n),
        "F_reflux": reflux + rng.normal(0, 0.3, n),
        "T_tray6": T6 + rng.normal(0, 0.08, n),
        "T_tray12": T12 + rng.normal(0, 0.08, n),
        "T_bottom": Tb + rng.normal(0, 0.10, n),
        "Q_reb": Q + rng.normal(0, 0.04, n),
        "F_bottom": Fb + rng.normal(0, 0.2, n),
        "L_sump": level_s + rng.normal(0, 0.5, n),
        "SP_tray6": SP,
    }, index=idx)
    proc.index.name = "time"
    proc.loc[shutdown, ["F_feed", "F_reflux", "F_bottom"]] *= 0.05
    proc.loc[shutdown, ["T_tray6", "T_tray12", "T_bottom"]] -= 25.0

    events = []
    # sensor fault: drifting bottom thermocouple (0.35 °C/day for 12 days, then replaced)
    t_drift = 0.88 * days
    drift = np.clip((t_d - t_drift) * 0.35, 0, None) * (t_d < t_drift + 12)
    proc["T_bottom"] += drift
    events.append((idx[0] + pd.Timedelta(days=t_drift), idx[0] + pd.Timedelta(days=t_drift + 12),
                   "sensor fault", "bottom thermocouple drifts +0.35 °C/day, replaced after 12 days"))
    # frozen historian values (communication loss): 3 episodes
    for _ in range(3):
        k0 = int(rng.uniform(0.05, 0.95) * n)
        L = int(rng.uniform(4, 10) / dt)
        tag = rng.choice(["T_tray12", "F_reflux", "P_top"])
        proc.iloc[k0:k0 + L, proc.columns.get_loc(tag)] = proc[tag].iloc[k0]
        events.append((idx[k0], idx[min(k0 + L, n - 1)], "frozen value",
                       f"{tag} flat-lined (communication loss)"))
    # spikes
    for tag in ["F_feed", "F_reflux", "F_bottom", "T_top"]:
        ks = rng.choice(n, size=int(0.0008 * n), replace=False)
        proc.iloc[ks, proc.columns.get_loc(tag)] *= rng.choice([0.0, 1.6, 2.5], size=len(ks))
    # gaps (historian outage)
    k0 = int(0.53 * n)
    L = int(6 / dt)
    proc.iloc[k0:k0 + L, :-1] = np.nan
    events.append((idx[k0], idx[k0 + L], "data gap", "historian outage, all tags missing"))
    events += [
        (idx[0] + pd.Timedelta(days=t_summer), idx[0] + pd.Timedelta(days=t_winter),
         "operating mode", "summer gasoline specification (lower tray-6 set point)"),
        (idx[0] + pd.Timedelta(days=t_crude - 6), idx[0] + pd.Timedelta(days=t_crude + 6),
         "feed change", "new crude: heavier feed shifts the temperature–composition relation"),
        (idx[0] + pd.Timedelta(days=t_clean - 1.5), idx[0] + pd.Timedelta(days=t_clean),
         "shutdown", "reboiler cleaning; fouling reset"),
    ]

    # not running: shutdown, the 3 hours after it, and the historian gap
    after = (t_d >= t_clean) & (t_d < t_clean + 3 / 24)
    running = ~shutdown & ~after & proc["F_feed"].notna().to_numpy()
    truth = pd.DataFrame({"C4_bottom": x, "zf": zf, "heavy": heavy, "eta": eta,
                          "mode": mode, "running": running}, index=idx)

    # --- laboratory --------------------------------------------------------------------------
    st, rt = _lab_schedule(rng, idx, hours=(6, 14, 22), jitter_min=12, delay_h=(1.5, 4.0),
                           miss_rate=0.04)
    xv = _value_at(st, idx, x)
    lab_val = xv * (1 + rng.normal(0, 0.03, len(st))) + rng.normal(0, 0.03, len(st))
    gross = rng.random(len(st)) < 0.012
    lab_val[gross] *= rng.choice([0.3, 2.2, 3.0], size=gross.sum())
    sd = _value_at(st, idx, shutdown.astype(float)) > 0
    lab = pd.DataFrame({"sample_time": st, "result_time": rt, "value": np.round(lab_val, 3),
                        "true": xv})[~sd].reset_index(drop=True)
    lab["gross_error"] = gross[~sd]

    # --- online gas chromatograph -------------------------------------------------------------
    gc_idx = pd.date_range(idx[0] + pd.Timedelta(minutes=30), idx[-1], freq="15min")
    gx = _value_at(gc_idx - pd.Timedelta(minutes=10), idx, x)
    tg = (gc_idx - idx[0]) / pd.Timedelta(days=1)
    t_cal = 0.70 * days
    bias = np.where(tg > t_cal, 0.012 * (tg - t_cal), 0.0)         # calibration drift
    bias = np.where(tg > t_cal + 25, 0.0, bias)                     # recalibrated
    gv = gx + bias + rng.normal(0, 0.04, len(gc_idx))
    ok = np.ones(len(gc_idx), bool)
    for frac, dur in [(0.18, 3.0), (0.47, 5.0), (0.93, 2.0)]:
        out = (tg >= frac * days) & (tg < frac * days + dur)
        ok &= ~out
        events.append((idx[0] + pd.Timedelta(days=frac * days),
                       idx[0] + pd.Timedelta(days=frac * days + dur),
                       "analyser outage", "gas chromatograph out of service"))
    events.append((idx[0] + pd.Timedelta(days=t_cal), idx[0] + pd.Timedelta(days=t_cal + 25),
                   "analyser drift", "gas chromatograph calibration drift (+0.012 mol%/day)"))
    analyser = pd.DataFrame({"value": np.round(gv, 3)}, index=gc_idx)[ok]
    analyser.index.name = "time"

    ev = pd.DataFrame(events, columns=["start", "end", "kind", "description"]).sort_values(
        "start").reset_index(drop=True)
    ev["start"] = pd.to_datetime(ev["start"]).dt.round("min")
    ev["end"] = pd.to_datetime(ev["end"]).dt.round("min")
    meta = {"name": "Pannon Column", "target": "C4_bottom", "unit": "mol %",
            "freq": f"{freq_min}min", "seed": seed, "tags": _COLUMN_TAGS,
            "spec": {"winter": 3.0, "summer": 1.5},
            "description": "Debutanizer: butane content of the bottom product (stabilised gasoline)."}
    return ProcessData(proc, lab, analyser, truth, ev, meta)


# --------------------------------------------------------------------------------------------
# Pannon Polymer – melt index during grade transitions
# --------------------------------------------------------------------------------------------
_POLYMER_TAGS = {
    "T_reactor": ("°C", "reactor bed temperature"),
    "P_C2": ("bar", "ethylene partial pressure"),
    "H2_C2": ("mol/mol", "hydrogen / ethylene ratio (online GC of the cycle gas)"),
    "C4_C2": ("mol/mol", "butene / ethylene ratio (comonomer)"),
    "F_cat": ("kg/h", "catalyst feed rate"),
    "F_C2": ("t/h", "ethylene make-up flow"),
    "prod_rate": ("t/h", "production rate (heat balance)"),
    "bed_mass": ("t", "bed mass"),
}

#: Grade recipes of the Pannon Polymer case: H2/C2 ratio, C4/C2 ratio, bed temperature,
#: and the nominal melt index [g/10 min].
POLYMER_GRADES = pd.DataFrame(
    {"H2_C2": [0.10, 0.22, 0.38, 0.60], "C4_C2": [0.030, 0.045, 0.040, 0.020],
     "T_reactor": [86.0, 88.0, 90.0, 92.0]},
    index=pd.Index(["A", "B", "C", "D"], name="grade"))


def _mi_inst(h2c2, c4c2, T, a0):
    """Instantaneous melt index: log-linear kinetic structure (McAuley–MacGregor type)."""
    return np.exp(a0 + 1.05 * np.log(h2c2) + 3.5 * c4c2 + 0.045 * (T - 88.0))


def make_polymer(days: int = 150, freq_min: int = 10, seed: int = 2026,
                 start: str = "2026-01-01") -> ProcessData:
    """Pannon Polymer: melt index (MI) of a gas-phase polyethylene reactor.

    The instantaneous MI of the polymer produced follows a log-linear kinetic relation of the
    hydrogen/ethylene ratio, the comonomer ratio and temperature; the MI of the product leaving
    the reactor is the residence-time weighted mixture of what has been produced, with a time
    constant equal to bed mass / production rate (a few hours).  Grade transitions change the
    recipe; a slow catalyst-activity change and a catalyst batch switch alter the kinetic
    constant ``a0`` (unmeasured).  MI is measured in the laboratory every 2 hours during
    transitions and every 4 hours otherwise, with a 1–1.5 h delay.

    The structure follows McAuley and MacGregor (1991), *On-line inference of polymer properties
    in an industrial polyethylene reactor*, AIChE Journal 37(6), 825–835.
    """
    rng = np.random.default_rng(seed)
    dt = freq_min / 60.0
    n = int(days * 24 / dt)
    idx = pd.date_range(start, periods=n, freq=f"{freq_min}min")
    t_d = np.arange(n) * dt / 24.0

    # campaign plan: grade sequence with durations of 3–8 days
    seq, k, plan = [], 0, np.empty(n, dtype=object)
    order = ["A", "B", "C", "D", "C", "B"]
    j = 0
    while k < n:
        L = int(rng.uniform(3, 8) * 24 / dt)
        g = order[j % len(order)]
        plan[k:k + L] = g
        seq.append((idx[k], g))
        k += L
        j += 1
    rec = POLYMER_GRADES.loc[plan]
    span = int(4 / dt)                                     # recipe moves are ramped over ~4 h
    H2 = pd.Series(rec["H2_C2"].to_numpy()).ewm(span=span).mean().to_numpy()
    C4 = pd.Series(rec["C4_C2"].to_numpy()).ewm(span=span).mean().to_numpy()
    T = pd.Series(rec["T_reactor"].to_numpy()).ewm(span=span).mean().to_numpy()
    H2 = H2 * np.exp(_ar1(rng, n, 0.97, 0.012))
    C4 = C4 * np.exp(_ar1(rng, n, 0.97, 0.01))
    T = T + _ar1(rng, n, 0.95, 0.08)
    Pc2 = 10.0 + _ar1(rng, n, 0.98, 0.05)
    Fcat = 1.6 + _ar1(rng, n, 0.99, 0.02)
    # catalyst activity: slow decline of the kinetic constant + batch switch at 55 %
    t_batch = 0.55 * days
    a0 = 2.2 - 0.0012 * t_d + np.where(t_d >= t_batch, 0.12, 0.0) + _ar1(rng, n, 0.999, 0.002)
    activity = 1.0 - 0.0015 * t_d + np.where(t_d >= t_batch, 0.08, 0.0)
    prod = 18.0 * activity * (Pc2 / 10.0) * (Fcat / 1.6) ** 0.6 + _ar1(rng, n, 0.95, 0.15)
    bed = 60.0 + _ar1(rng, n, 0.995, 0.3)
    mi_i = _mi_inst(H2, C4, T, a0)
    lnmi = np.empty(n)
    lnmi[0] = np.log(mi_i[0])
    for k in range(1, n):
        tau = bed[k] / max(prod[k], 1.0)                    # residence time [h]
        lnmi[k] = lnmi[k - 1] + dt / tau * (np.log(mi_i[k]) - lnmi[k - 1])
    mi = np.exp(lnmi)

    proc = pd.DataFrame({
        "T_reactor": T + rng.normal(0, 0.05, n),
        "P_C2": Pc2 + rng.normal(0, 0.02, n),
        "H2_C2": H2 * (1 + rng.normal(0, 0.01, n)),
        "C4_C2": C4 * (1 + rng.normal(0, 0.01, n)),
        "F_cat": Fcat + rng.normal(0, 0.01, n),
        "F_C2": prod * 1.02 + rng.normal(0, 0.2, n),
        "prod_rate": prod + rng.normal(0, 0.25, n),
        "bed_mass": bed + rng.normal(0, 0.3, n),
        "grade": plan,
    }, index=idx)
    proc.index.name = "time"

    # laboratory: every 2 h within 12 h of a recipe change, otherwise every 4 h
    change = np.r_[False, plan[1:] != plan[:-1]]
    tchg = idx[change]
    st = []
    t = idx[0] + pd.Timedelta(hours=1)
    while t < idx[-1]:
        st.append(t + pd.Timedelta(minutes=float(rng.normal(0, 8))))
        near = len(tchg) and np.min(np.abs((tchg - t) / pd.Timedelta(hours=1))) < 12
        t += pd.Timedelta(hours=2 if near else 4)
    st = pd.DatetimeIndex(st).round("s")
    st = st[(st > idx[0]) & (st < idx[-1])]
    rt = (st + pd.to_timedelta(rng.uniform(1.0, 1.5, len(st)), unit="h")).round("s")
    mv = _value_at(st, idx, mi)
    lab = pd.DataFrame({"sample_time": st, "result_time": rt,
                        "value": np.round(mv * np.exp(rng.normal(0, 0.04, len(st))), 3),
                        "true": mv})
    events = [(s, s + pd.Timedelta(hours=12), "grade transition", f"start of grade {g}")
              for s, g in seq[1:]]
    events.append((idx[0] + pd.Timedelta(days=t_batch), idx[0] + pd.Timedelta(days=t_batch + 1),
                   "catalyst batch", "new catalyst batch: higher activity and kinetic constant"))
    ev = pd.DataFrame(events, columns=["start", "end", "kind", "description"])
    truth = pd.DataFrame({"MI": mi, "MI_inst": mi_i, "a0": a0, "tau": bed / prod}, index=idx)
    meta = {"name": "Pannon Polymer", "target": "MI", "unit": "g/10 min", "seed": seed,
            "freq": f"{freq_min}min", "tags": _POLYMER_TAGS,
            "description": "Gas-phase polyethylene reactor: melt index during grade transitions."}
    return ProcessData(proc, lab, None, truth, ev, meta)


# --------------------------------------------------------------------------------------------
# Pannon Spectra – NIR-like spectra for PAT and data fusion
# --------------------------------------------------------------------------------------------
def make_spectra(n: int = 480, n_wl: int = 300, seed: int = 2026) -> ProcessData:
    """Pannon Spectra: near-infrared-like absorbance spectra of a three-component blend.

    The analyte concentration (``conc``, w/w %) is the target.  Each spectrum is the
    Beer–Lambert sum of three Gaussian-band component spectra, distorted by a baseline offset
    and slope, multiplicative scatter (path length), a temperature-dependent band shift and
    detector noise.  Process variables (temperature, flows of the two feed streams, density)
    measured at the same time allow spectra and process data to be fused.  The second half of
    the samples is recorded after a lamp change (an instrument-to-instrument shift), which makes
    calibration transfer and model maintenance visible.

    Returns a :class:`ProcessData` whose ``process`` frame holds the process variables, ``meta``
    holds the wavelength grid, and the spectra are in ``meta['spectra']`` (a DataFrame with one
    column per wavelength).
    """
    rng = np.random.default_rng(seed)
    wl = np.linspace(1100, 2500, n_wl)
    idx = pd.date_range("2026-03-01", periods=n, freq="45min")

    def band(c, w, h):
        return h * np.exp(-0.5 * ((wl[None, :] - c) / w) ** 2)

    # component concentrations (closure: sum = 100)
    F1 = 40 + _ar1(rng, n, 0.95, 2.0)
    F2 = 25 + _ar1(rng, n, 0.95, 2.0)
    analyte = np.clip(F1 / (F1 + F2) * 30 + _ar1(rng, n, 0.9, 1.2), 2, 40)
    second = np.clip(25 - 0.4 * analyte + _ar1(rng, n, 0.9, 1.5), 2, 40)
    solvent = 100 - analyte - second
    T = 45 + _ar1(rng, n, 0.97, 0.8)
    shift = 0.6 * (T - 45)                                         # nm per °C band shift
    S = np.zeros((n, n_wl))
    for i in range(n):
        s = shift[i]
        a = band(1720 + s, 35, 0.9) + band(2310 + s, 30, 0.7) + band(1210 + s, 25, 0.25)
        b = band(1680 + s, 45, 0.7) + band(2270 + s, 40, 0.8)
        c = band(1450 + 0.4 * s, 60, 1.0) + band(1940 + 0.4 * s, 70, 1.4)
        S[i] = (analyte[i] * a + second[i] * b + solvent[i] * c)[0] / 100.0
    path = rng.normal(1.0, 0.12, n)                               # multiplicative scatter
    offset = rng.normal(0.0, 0.08, n)
    slope = rng.normal(0.0, 6e-5, n)
    lamp = (np.arange(n) >= n // 2).astype(float)
    X = path[:, None] * S + offset[:, None] + slope[:, None] * (wl[None, :] - 1100) \
        + lamp[:, None] * (0.05 + 6e-5 * (wl[None, :] - 1100)) \
        + rng.normal(0, 0.002, (n, n_wl))
    spectra = pd.DataFrame(X, index=idx, columns=[f"{w:.0f}" for w in wl])
    proc = pd.DataFrame({"T": T + rng.normal(0, 0.1, n), "F1": F1 + rng.normal(0, 0.3, n),
                         "F2": F2 + rng.normal(0, 0.3, n),
                         "density": 0.80 + 0.0012 * analyte - 0.0008 * (T - 45)
                         + rng.normal(0, 0.0015, n)}, index=idx)
    proc.index.name = "time"
    lab = pd.DataFrame({"sample_time": idx, "result_time": idx + pd.Timedelta(hours=1),
                        "value": np.round(analyte + rng.normal(0, 0.15, n), 2), "true": analyte})
    ev = pd.DataFrame([(idx[n // 2], idx[-1], "instrument change", "spectrometer lamp replaced")],
                      columns=["start", "end", "kind", "description"])
    truth = pd.DataFrame({"conc": analyte, "second": second, "path": path}, index=idx)
    meta = {"name": "Pannon Spectra", "target": "conc", "unit": "w/w %", "seed": seed,
            "wavelengths": wl, "spectra": spectra,
            "tags": {"T": ("°C", "sample temperature"), "F1": ("kg/h", "feed 1"),
                     "F2": ("kg/h", "feed 2"), "density": ("g/cm³", "density meter")},
            "description": "NIR-like spectra and process variables of a blending step."}
    return ProcessData(proc, lab, None, truth, ev, meta)


# --------------------------------------------------------------------------------------------
# Blending tank – input estimation benchmark
# --------------------------------------------------------------------------------------------
BLENDING_NOMINAL = np.array([1.0, 0.8, 1.2, 0.6, 1.5])


def make_blending(n: int = 600, seed: int = 2026, volume: float = 1.0, dt: float = 1.0,
                  noise: float = 0.002) -> pd.DataFrame:
    """Well-mixed blending tank with five inlet streams of unmeasured property.

    The benchmark of Abonyi (2019): constant volume ``V = 1``,
    five inlet streams with flows around 0.06 (measured), inlet properties ``u_i`` that change
    stepwise and carry slow non-stationary disturbances (a drift ``k/150``-type ramp and a
    periodic term ``sin(k/13.6)``), and the outlet property measured with noise.  The inlet
    properties stay within ±20 % of their nominal values (``BLENDING_NOMINAL``) – the prior
    knowledge used as bounds.

    Returns a DataFrame with flows ``q1…q5``, the measured outlet ``x`` and the true inlet
    properties ``u1…u5`` (the hidden truth) at every sampling instant.
    """
    rng = np.random.default_rng(seed)
    m = len(BLENDING_NOMINAL)
    k = np.arange(n)
    q = 0.06 * np.exp(np.column_stack([_ar1(rng, n, 0.97, 0.08) for _ in range(m)]))
    u = np.tile(BLENDING_NOMINAL, (n, 1)).astype(float)
    for i in range(m):                                   # stepwise changes, 3–5 per stream
        for t0 in np.sort(rng.choice(np.arange(40, n - 40), size=rng.integers(3, 6), replace=False)):
            u[t0:, i] = BLENDING_NOMINAL[i] * rng.uniform(0.86, 1.14)
    u[:, 0] += 0.10 * BLENDING_NOMINAL[0] * (k / n)                  # slow drift
    u[:, 2] += 0.06 * BLENDING_NOMINAL[2] * np.sin(k / 13.6)         # periodic disturbance
    u = np.clip(u, 0.8 * BLENDING_NOMINAL, 1.2 * BLENDING_NOMINAL)
    x = np.empty(n)
    x[0] = (q[0] @ u[0]) / q[0].sum()
    for t in range(1, n):
        qq = q[t - 1].sum()
        a = np.exp(-qq * dt / volume)
        x[t] = a * x[t - 1] + (1 - a) * (q[t - 1] @ u[t - 1]) / qq
    df = pd.DataFrame(q, columns=[f"q{i + 1}" for i in range(m)])
    df["x"] = x + rng.normal(0, noise, n)
    for i in range(m):
        df[f"u{i + 1}"] = u[:, i]
    df.index.name = "k"
    return df


# --------------------------------------------------------------------------------------------
# Assembly line – activity-time software sensor
# --------------------------------------------------------------------------------------------
ACTIVITY_NOMINAL = pd.Series([12.0, 20.0, 8.0, 30.0, 15.0, 25.0, 10.0, 18.0],
                             index=[f"a{j + 1}" for j in range(8)], name="seconds")
STATION_ACTIVITIES = {1: ["a1", "a2", "a3"], 2: ["a2", "a3", "a4", "a5"], 3: ["a1", "a5", "a6"],
                      4: ["a4", "a6", "a7"], 5: ["a3", "a7", "a8"], 6: ["a1", "a2", "a8"]}


def make_assembly_line(n_products: int = 1000, n_types: int = 24, seed: int = 2026) -> dict:
    """Paced assembly line with fixture sensors: activity times of a wire-harness-type product.

    A simplified version of the benchmark of Ruppert and Abonyi (2018).  Products of
    ``n_types`` variants are built on six workstations; each station performs some of eight
    activity types (``STATION_ACTIVITIES``), a product variant needs a known number of each
    activity (its bill of activities), and the fixture sensors record the time a product spends
    at each station.  Station time = operator efficiency × Σ counts × activity times + noise.

    Planted changes: activity ``a2`` becomes 15 % slower from the 200th product (a new supplier
    of a component), ``a5`` 20 % slower from the 300th, and the operator of station 2 works
    10 % slower from the 250th product.

    Returns a dict with ``records`` (one row per product and station: product, variant,
    station, activity counts, station time), ``truth`` (activity times and efficiencies per
    product) and ``bom`` (activity counts of the variants).
    """
    rng = np.random.default_rng(seed)
    acts = list(ACTIVITY_NOMINAL.index)
    bom = pd.DataFrame(rng.poisson(lam=rng.uniform(1.5, 5.0, size=(n_types, len(acts)))) + 1,
                       columns=acts, index=[f"V{v + 1:02d}" for v in range(n_types)])
    variants = rng.choice(bom.index, size=n_products)
    rows, truth = [], []
    for p in range(n_products):
        theta = ACTIVITY_NOMINAL.copy()
        if p >= 200:
            theta["a2"] *= 1.15
        if p >= 300:
            theta["a5"] *= 1.20
        eff = {s: 1.0 for s in STATION_ACTIVITIES}
        if p >= 250:
            eff[2] = 1.10
        v = variants[p]
        for s, A in STATION_ACTIVITIES.items():
            c = bom.loc[v, A]
            t = eff[s] * float(c @ theta[A]) * (1 + rng.normal(0, 0.03)) + rng.normal(0, 2.0)
            row = {"product": p, "variant": v, "station": s, "time": t}
            row.update({a: (int(c[a]) if a in A else 0) for a in acts})
            rows.append(row)
        tr = {"product": p, **theta.to_dict(), **{f"eff_{s}": e for s, e in eff.items()}}
        truth.append(tr)
    return {"records": pd.DataFrame(rows), "truth": pd.DataFrame(truth).set_index("product"),
            "bom": bom, "activities": acts, "stations": STATION_ACTIVITIES}


# --------------------------------------------------------------------------------------------
# Pannon Furnace – energy monitoring and targeting
# --------------------------------------------------------------------------------------------
_FURNACE_TAGS = {
    "F_feed": ("t/h", "feed rate to the furnace"),
    "rho_feed": ("kg/m3", "feed density (heavier feed needs more heat)"),
    "T_in": ("°C", "feed temperature after the preheat train"),
    "COT": ("°C", "coil outlet temperature (set by the product campaign)"),
    "T_amb": ("°C", "ambient temperature"),
    "O2": ("vol %", "excess oxygen in the flue gas"),
    "T_stack": ("°C", "stack temperature"),
    "Q_fuel": ("GJ/h", "fired duty: fuel gas flow × heating value"),
}


def make_furnace(days: int = 365, seed: int = 2026, start: str = "2026-01-01") -> ProcessData:
    """Pannon Furnace: fired duty of a crude/vacuum furnace for energy monitoring.

    Hourly data of one year.  The fired duty that a *well-run* furnace needs – the energy target –
    follows from the heat absorbed by the feed (rate, density, heating from the preheat-train
    outlet to the coil outlet temperature) and from the efficiency of a clean furnace at its
    design excess air.  Three product campaigns (different feed rates, densities and coil
    outlet temperatures) alternate.  The measured duty exceeds the target because of

    * fouling of the preheat train: the feed arrives colder by up to 14 °C before a cleaning
      at 60 % of the year;
    * operating practice: periods with too much excess oxygen;
    * a burner fault (high stack temperature) for nine days in autumn.

    ``truth`` contains the energy target ``Q_target``, the campaign label and the excess duty
    of each cause, so that targeting models and root-cause analyses can be checked.
    """
    rng = np.random.default_rng(seed)
    n = days * 24
    idx = pd.date_range(start, periods=n, freq="h")
    t_d = np.arange(n) / 24.0
    campaigns = {"light": (310.0, 840.0, 355.0), "medium": (280.0, 870.0, 368.0),
                 "heavy": (250.0, 905.0, 382.0)}                   # F, rho, COT
    names = list(campaigns)
    label = np.empty(n, dtype=object)
    k = 0
    j = 0
    while k < n:
        L = int(rng.uniform(8, 25) * 24)
        label[k:k + L] = names[(j + rng.integers(0, 2)) % 3]
        k += L
        j += 1
    F0 = np.array([campaigns[c][0] for c in label])
    R0 = np.array([campaigns[c][1] for c in label])
    C0 = np.array([campaigns[c][2] for c in label])
    smooth = lambda v, s: pd.Series(v).ewm(span=s).mean().to_numpy()  # noqa: E731
    F = smooth(F0, 18) * (1 + _ar1(rng, n, 0.98, 0.006))
    rho = smooth(R0, 18) + _ar1(rng, n, 0.99, 0.8)
    COT = smooth(C0, 10) + _ar1(rng, n, 0.9, 0.4)
    T_amb = 11 - 11 * np.cos(2 * np.pi * (t_d - 15) / 365) + _ar1(rng, n, 0.97, 0.9) \
        + 4 * np.sin(2 * np.pi * t_d)
    t_clean = 0.60 * days
    age = np.where(t_d < t_clean, t_d, t_d - t_clean)
    fouling = 14.0 * (1 - np.exp(-age / 120.0)) * np.where(t_d < t_clean, 1.0, 0.55)
    T_in0 = 238.0 + 0.04 * (T_amb - 11) + _ar1(rng, n, 0.95, 0.6)
    T_in = T_in0 - fouling
    o2_set = 2.5                                             # design excess oxygen
    o2_bad = np.zeros(n)
    for _ in range(6):                                       # periods of poor excess-air control
        s0 = int(rng.uniform(0, n - 24 * 10))
        o2_bad[s0:s0 + int(rng.uniform(3, 9) * 24)] = rng.uniform(1.2, 2.2)
    O2 = o2_set + o2_bad + _ar1(rng, n, 0.9, 0.12)
    t_burn = int(0.78 * n)
    burner = np.zeros(n)
    burner[t_burn:t_burn + 9 * 24] = 1.0
    cp = 2.6e-3 * (1 + 0.0008 * (rho - 870))                # GJ/(t·K), heavier feed – higher cp
    absorbed = F * cp * (COT - T_in) + F * 0.12 * (rho - 800) / 100      # sensible + vaporisation
    absorbed_clean = F * cp * (COT - T_in0) + F * 0.12 * (rho - 800) / 100
    T_stack = 165 + 0.45 * (COT - 360) + 6 * (O2 - 2.5) + 0.25 * (T_amb - 11) + 45 * burner \
        + _ar1(rng, n, 0.9, 1.5)
    # efficiency: stack loss grows with stack temperature and excess air
    eta = 1 - (0.0215 + 0.0016 * (O2 - 2.5)) * (T_stack - T_amb) / 100 * 2.4
    eta_ref = 1 - 0.0215 * (165 + 0.45 * (COT - 360) + 0.25 * (T_amb - 11) - T_amb) / 100 * 2.4
    Q = absorbed / eta
    Q_target = absorbed_clean / eta_ref
    proc = pd.DataFrame({
        "F_feed": F + rng.normal(0, 0.8, n), "rho_feed": rho + rng.normal(0, 0.5, n),
        "T_in": T_in + rng.normal(0, 0.3, n), "COT": COT + rng.normal(0, 0.3, n),
        "T_amb": T_amb + rng.normal(0, 0.2, n), "O2": O2 + rng.normal(0, 0.05, n),
        "T_stack": T_stack + rng.normal(0, 0.8, n),
        "Q_fuel": Q * (1 + rng.normal(0, 0.006, n))}, index=idx)
    proc.index.name = "time"
    excess_fouling = absorbed / eta - absorbed_clean / eta
    truth = pd.DataFrame({"Q_target": Q_target, "campaign": label,
                          "excess_fouling": excess_fouling,
                          "excess_air_and_burner": absorbed_clean / eta - Q_target,
                          "fouling_K": fouling, "burner_fault": burner.astype(bool)}, index=idx)
    ev = [(idx[0] + pd.Timedelta(days=t_clean), idx[0] + pd.Timedelta(days=t_clean + 2),
           "cleaning", "preheat train cleaned"),
          (idx[t_burn], idx[min(t_burn + 9 * 24, n - 1)], "burner fault", "burner fault, high stack temperature")]
    starts = np.flatnonzero(np.diff(o2_bad > 0, prepend=0) == 1)
    ends = np.flatnonzero(np.diff(o2_bad > 0, append=0) == -1)
    ev += [(idx[s], idx[e], "excess air", "poor excess-air control") for s, e in zip(starts, ends)]
    events = pd.DataFrame(ev, columns=["start", "end", "kind", "description"]).sort_values("start")
    meta = {"name": "Pannon Furnace", "target": "Q_target", "unit": "GJ/h", "seed": seed,
            "freq": "1h", "tags": _FURNACE_TAGS,
            "description": "Fired furnace: energy targeting and monitoring."}
    return ProcessData(proc, pd.DataFrame(columns=["sample_time", "result_time", "value"]), None,
                       truth, events.reset_index(drop=True), meta)


# --------------------------------------------------------------------------------------------
# classic benchmarks (download)
# --------------------------------------------------------------------------------------------
def _openml(data_id: int) -> pd.DataFrame:  # pragma: no cover - needs network
    from sklearn.datasets import fetch_openml
    try:
        return fetch_openml(data_id=data_id, as_frame=True, parser="auto").frame
    except Exception as exc:  # noqa: BLE001
        raise ConnectionError(
            f"The OpenML dataset {data_id} could not be downloaded ({exc}). The benchmark data "
            "of Fortuna et al. (2007) are not redistributed with pysoftsensor; download them "
            f"from https://www.openml.org/d/{data_id} or use the simulated cases (make_column, "
            "make_polymer, make_spectra).") from exc


def load_debutanizer() -> pd.DataFrame:  # pragma: no cover - needs network
    """Debutanizer benchmark of Fortuna et al. (2007): inputs u1–u7, output y (butane).

    Downloaded from OpenML (dataset 23516, 2394 samples; needs internet access).
    """
    return _openml(23516)


def load_sru() -> pd.DataFrame:  # pragma: no cover - needs network
    """Sulphur recovery unit benchmark of Fortuna et al. (2007): five inputs, two outputs.

    Downloaded from OpenML (dataset 23515; needs internet access).
    """
    return _openml(23515)


# --------------------------------------------------------------------------- machine states
#: state: (number of windows, z-axis tones (Hz, amplitude), x/y amplitude, broadband noise)
MACHINE_STATES = {
    "production":       (1185, [(0.6, 0.050), (2.4, 0.060), (4.2, 0.030)], 0.035, 0.030),
    "downtime":         (729,  [(0.6, 0.006)], 0.006, 0.012),
    "localisation":     (167,  [(0.6, 0.035), (2.4, 0.030)], 0.025, 0.025),
    "part replacement": (146,  [(0.5, 0.015), (3.0, 0.012)], 0.012, 0.018),
    "tool replacement": (20,   [(1.0, 0.020), (3.6, 0.015)], 0.012, 0.016),
    "transition":       (52,   [(0.6, 0.030), (2.4, 0.040), (4.2, 0.012)], 0.025, 0.022),
}


def make_machine_states(window_s: float = 10.0, fs: float = 24.0, mislabel: float = 0.08,
                        seed: int = 11) -> dict:
    """Vibration windows of a CNC machine with logged operating states.

    A three-axis accelerometer on top of the machine is sampled at ``fs`` Hz (24 Hz, as the
    low-cost MEMS sensor of the retrofitting study of Kummer et al., 2022).  Every window of
    ``window_s`` seconds belongs to one of six states with very different frequencies --
    production and downtime dominate, tool replacement is rare (:data:`MACHINE_STATES`).
    Each state leaves its fingerprint in the spectrum: characteristic tones whose frequency
    and amplitude vary from window to window, plus broadband noise.  A fraction ``mislabel``
    of the production and downtime windows carries the wrong label, as manual logging does.

    Returns a dict with ``signals`` (array windows × 3 axes × samples), ``labels`` (the
    logged state of each window), ``true_labels``, ``fs`` and ``features`` -- a DataFrame of
    the mean power spectral density in five 1-Hz bands per axis (0-1 ... 4-5 Hz), log10.
    """
    from .prep import band_powers
    rng = np.random.default_rng(seed)
    n = int(window_s * fs)
    t = np.arange(n) / fs
    sig, lab = [], []
    for state, (count, tones, a_xy, noise) in MACHINE_STATES.items():
        for _ in range(count):
            w = np.zeros((3, n))
            for f, a in tones:
                ff = f * rng.normal(1, 0.10)
                aa = a * rng.lognormal(0, 0.45)
                ph = rng.uniform(0, 2 * np.pi)
                w[2] += aa * np.sin(2 * np.pi * ff * t + ph)
                w[0] += 0.4 * aa * np.sin(2 * np.pi * ff * t + ph + 1.0)
                w[1] += 0.3 * aa * np.sin(2 * np.pi * ff * t + ph + 2.0)
            w[:2] += a_xy * rng.lognormal(0, 0.4) * rng.standard_normal((2, n)) * 0.5
            w += noise * rng.lognormal(0, 0.35) * rng.standard_normal((3, n))
            sig.append(w)
            lab.append(state)
    sig = np.array(sig)
    true = np.array(lab, dtype=object)
    logged = true.copy()
    swap = np.isin(true, ["production", "downtime"]) & (rng.random(len(true)) < mislabel)
    logged[swap] = np.where(true[swap] == "production", "downtime", "production")
    bands = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5.01)]
    feats = {}
    for a, axis in enumerate("xyz"):
        P = band_powers(sig[:, a, :], fs, bands, nperseg=n)
        for b, (lo, hi) in enumerate(bands):
            feats[f"p{axis}_{lo}-{int(hi)}Hz"] = np.log10(P[:, b] + 1e-12)
    order = rng.permutation(len(true))
    return {"signals": sig[order], "labels": logged[order], "true_labels": true[order], "fs": fs,
            "features": pd.DataFrame(feats).iloc[order].reset_index(drop=True)}
