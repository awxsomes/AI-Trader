"""Return definitions and rolling regression of Gao, Han, Li & Zhou (2018).

Timestamps: one-minute bars are labelled by their start. The price "at" time T
is the close of the bar that ends at T, i.e. the last trade before T:
  P_10:00  = close of the 09:59 bar        (known at 10:00:00)
  P_15:30  = close of the 15:29 bar        (known at 15:30:00)
  P_close  = official daily close, only ever used for completed sessions.
r_early = P_10:00 / (prior official close x adjustment) - 1, where the adjustment
is 1 except on a split or ex-dividend morning and is public before the open.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qtp.data.calendar import Session
from qtp.data.panel import MarketView

HALF_HOUR = pd.Timedelta(minutes=30)
STALE = pd.Timedelta(minutes=5)         # a price older than this is not "at" T


def _ns(t):
    return pd.Timestamp(t).as_unit("ns").value


def price_at(ends: np.ndarray, close: np.ndarray, t: pd.Timestamp) -> float:
    """Last close of a bar ending at or before t, NaN if older than STALE."""
    k = np.searchsorted(ends, _ns(t), side="right") - 1
    while k >= 0 and _ns(t) - ends[k] <= STALE.value:
        if np.isfinite(close[k]):
            return float(close[k])
        k -= 1
    return np.nan


@dataclass
class Early:
    r_early: float
    ex_date: bool
    volume: float       # first half hour, shares
    vol: float          # realised volatility of one-minute returns


def early_features(view: MarketView, j: int, s: Session, prev: Session) -> Early | None:
    """First-half-hour features for session s; needs view.now >= open + 30 min."""
    t10 = s.open + HALF_HOUR
    if view.now < t10:
        raise ValueError("early return requested before 10:00")
    d_end = view.ends("daily")
    k = len(d_end) - 1
    while k >= 0 and d_end[k] > prev.close:
        k -= 1
    if k < 0 or d_end[k] != prev.close:
        return None                                   # prior session missing: no signal
    c_prev = view.history("daily", "close")[k, j]
    adj = view.history("daily", "next_factor")[k, j]
    ends = view.ends("min1").asi8
    lo, hi = np.searchsorted(ends, _ns(s.open), side="right"), np.searchsorted(ends, _ns(t10), side="right")
    c = view.history("min1", "close")[lo:hi, j]
    if np.isfinite(c).sum() < 20:                      # incomplete opening half hour
        return None
    p10 = price_at(ends[lo:hi], c, t10)
    if not (np.isfinite(p10) and np.isfinite(c_prev) and np.isfinite(adj)):
        return None
    c = c[np.isfinite(c)]
    return Early(p10 / (c_prev * adj) - 1.0, abs(adj - 1) > 1e-7,
                 float(np.nansum(view.history("min1", "volume")[lo:hi, j])), float(np.std(np.diff(np.log(c)))))


def late_return(view: MarketView, j: int, s: Session) -> float:
    """Final-half-hour return of a session that has already closed."""
    if view.now < s.close:
        raise ValueError("late return requested before the close")
    d_end = view.ends("daily")
    k = d_end.searchsorted(s.close)
    if k >= len(d_end) or d_end[k] != s.close:
        return np.nan
    p = price_at(view.ends("min1").asi8, view.history("min1", "close")[:, j], s.close - HALF_HOUR)
    return float(view.history("daily", "close")[k, j] / p - 1.0)


@dataclass
class Fit:
    alpha: float
    beta: float
    se_beta: float          # Newey-West
    r2: float
    n: int
    late_vol: float

    def predict(self, x: float) -> float:
        return self.alpha + self.beta * x


def ols_nw(x: np.ndarray, y: np.ndarray, lags: int | None = None) -> Fit:
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    L = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, L + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (L + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi
    tss = ((y - y.mean()) ** 2).sum()
    return Fit(float(b[0]), float(b[1]), float(np.sqrt(V[1, 1])),
               float(1 - (e @ e) / tss) if tss > 0 else np.nan, n, float(y.std(ddof=1)))


def rolling_forecast(tab: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Prediction for each row from the `lookback` rows strictly before it."""
    x, y = tab["r_early"].to_numpy(), tab["r_late"].to_numpy()
    out = np.full((len(tab), 5), np.nan)
    for i in range(lookback, len(tab)):
        f = ols_nw(x[i - lookback:i], y[i - lookback:i])
        out[i] = f.predict(x[i]), y[i - lookback:i].mean(), f.alpha, f.beta, f.se_beta
    return pd.DataFrame(out, index=tab.index, columns=["pred", "hist_mean", "alpha", "beta", "se_beta"])


def oos_r2(y, pred, bench) -> float:
    """Campbell-Thompson out-of-sample R-squared (the paper's eq. 4)."""
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(bench)
    return float(1 - ((y - pred)[ok] ** 2).sum() / ((y - bench)[ok] ** 2).sum())
