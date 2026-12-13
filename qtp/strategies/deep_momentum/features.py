"""Causal features of Lim, Zohren & Roberts (2019), sections III.A and V.B.

Row t uses closes up to and including t. With sigma_t the ex-ante daily
volatility (EWM standard deviation of returns, 60-day span):
  normalised return over h days   r[t-h,t] / (sigma_t sqrt(h)),  h in {1,21,63,126,252}
  MACD (eqs. 4-6)  q = (m(S) - m(L)) / std_63(price),  Y = q / std_252(q)
      with EWM half-life log(0.5)/log(1 - 1/S), i.e. alpha = 1/S
Winsorising follows appendix A: the closes are capped at 5 EWM standard
deviations from their EWM mean (252-day half-life).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ["ret_1", "ret_21", "ret_63", "ret_126", "ret_252", "macd_8_24", "macd_16_48", "macd_32_96"]
EXTRA = ["atr_14", "rsi_14", "rel_volume", "vwap_gap_20"]


def winsorise(px: pd.DataFrame, halflife: int, k: float) -> pd.DataFrame:
    m = px.ewm(halflife=halflife, min_periods=20).mean()
    sd = px.ewm(halflife=halflife, min_periods=20).std()
    return px.clip(m - k * sd, m + k * sd).where(m.notna() & sd.notna(), px)


def ewm_vol(close: pd.DataFrame, span: int) -> pd.DataFrame:
    return close.pct_change(fill_method=None).ewm(span=span, min_periods=span).std()


def macd(px: pd.DataFrame, s: int, l: int) -> pd.DataFrame:
    m = lambda w: px.ewm(alpha=1.0 / w, min_periods=w).mean()
    q = (m(s) - m(l)) / px.rolling(63, min_periods=63).std()
    return q / q.rolling(252, min_periods=126).std()


def macd_position(y: pd.DataFrame | np.ndarray):
    """Baz et al. position sizing, the paper's eq. 7."""
    return y * np.exp(-(y ** 2) / 4) / 0.89


def build(fields: dict[str, pd.DataFrame], c: dict, extra: bool = False) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Returns (T, N, F) features, their names, and the ex-ante volatility."""
    close = fields["close"]
    px = winsorise(close, c["winsor_halflife"], c["winsor_k"])
    vol = ewm_vol(px, c["vol_span"])
    cols = {f"ret_{h}": px.pct_change(h, fill_method=None) / (vol * np.sqrt(h)) for h in c["return_horizons"]}
    cols |= {f"macd_{a}_{b}": macd(px, a, b) for a, b in c["macd_pairs"]}
    if extra:
        hi, lo, v = fields["high"], fields["low"], fields["volume"]
        prev = close.shift(1)
        tr = np.maximum(hi - lo, np.maximum((hi - prev).abs(), (lo - prev).abs()))
        cols["atr_14"] = (tr.rolling(14).mean() / close) / vol
        d = close.diff()
        up = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
        cols["rsi_14"] = (up / (up + dn) - 0.5) * 4
        cols["rel_volume"] = np.log((v + 1) / (v.rolling(20).mean() + 1)).clip(-3, 3)
        # daily-bar proxy for a 20-day VWAP, from typical prices
        vw = ((hi + lo + close) / 3 * v).rolling(20).sum() / v.rolling(20).sum()
        cols["vwap_gap_20"] = (close / vw - 1) / (vol * np.sqrt(20))
    X = np.stack([f.to_numpy(float) for f in cols.values()], axis=-1)
    X[~np.isfinite(X)] = np.nan
    return X, list(cols), vol


class Scaler:
    """Per-feature standardisation fitted on training rows only."""

    def __init__(self, mean=None, std=None, upto: str | None = None):
        self.mean, self.std, self.upto = mean, std, upto

    def fit(self, X: np.ndarray, upto: str):
        F = X.reshape(-1, X.shape[-1])
        F = F[np.isfinite(F).all(axis=1)]
        self.mean, self.std, self.upto = F.mean(0), F.std(0) + 1e-8, upto
        return self

    def transform(self, X):
        return np.clip((X - self.mean) / self.std, -10, 10)

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "upto": self.upto}

    @classmethod
    def from_state(cls, s):
        return cls(np.array(s["mean"]), np.array(s["std"]), s["upto"])


def entry_aligned_returns(opens: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """Return earned by a position decided after close t: entered at the open of
    t+1 and held until the open of t+2. Missing for the last two rows."""
    return opens.shift(-2) / opens.shift(-1) - 1
