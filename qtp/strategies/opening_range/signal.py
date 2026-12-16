"""Stock selection, shared by the backtest and live trading."""
from __future__ import annotations

import numpy as np
import pandas as pd


def relative_volume(op: pd.DataFrame, k: pd.Series | None, n: int, sessions: pd.DatetimeIndex) -> pd.Series:
    """Opening volume over its mean in the n previous sessions. A session without a
    bar counts as zero volume. k converts raw shares to a split-free unit."""
    v = op["volume"] * (1.0 if k is None else k)
    w = pd.DataFrame({"t": op["t"], "s": op["symbol"], "v": v}).pivot(index="t", columns="s", values="v")
    w = w.reindex(sessions)
    avg = w.fillna(0.0).rolling(n, min_periods=n).mean().shift(1)
    rv = (w / avg.where(avg > 0)).stack()
    return rv.reindex(pd.MultiIndex.from_arrays([op["t"], op["symbol"]])).set_axis(op.index)


def rank(day: pd.DataFrame, c: dict) -> pd.DataFrame:
    """One day's eligible stocks with open, high, low, close (opening range), rel_volume
    and atr -> the stocks to trade, best first. A doji gives no trade."""
    d = day[(day["rel_volume"] >= c["min_rel_volume"]) & (day["close"] != day["open"]) & (day["atr"] > 0)]
    d = d.sort_values(["rel_volume", "symbol"], ascending=[False, True]).head(c["top"])
    side = np.sign(d["close"] - d["open"])
    return d.assign(side=side, level=np.where(side > 0, d["high"], d["low"]))


def shares(equity, level, atr, c, leverage=None):
    """Equal capital slots. The loss at the stop is risk_per_trade of the slot,
    capped by leverage, so a day on which every stop is hit costs about 1%."""
    slot = equity / c["top"]
    lev = c["max_leverage"] if leverage is None else leverage
    return np.minimum(slot * c["risk_per_trade"] / (c["stop_atr"] * atr), slot * lev / level)
