"""Backtest on one-minute consolidated bars.

Inside the minute of entry the bar does not say whether the stop was touched
before or after the entry. Both answers are computed: "best" assumes the stop
survived unless the minute also closed beyond it, "worst" assumes it was hit.
The truth lies between them. A gap through a level fills at the bar's open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.data.calendar import default_calendar
from qtp.strategies.opening_range import data as D
from qtp.strategies.opening_range.signal import rank, relative_volume, shares


def picks(features: pd.DataFrame, op: pd.DataFrame, c: dict, start, end) -> pd.DataFrame:
    op = op.drop_duplicates(["symbol", "t"]).copy()
    op["t"] = pd.DatetimeIndex(op["t"]).tz_convert("America/New_York").normalize().tz_localize(None)
    op = op.merge(features[["symbol", "t", "atr", "avg_volume", "k", "open"]].rename(columns={"open": "day_open"}),
                  on=["symbol", "t"], how="left")
    ss = default_calendar().between(op["t"].min(), end)
    op["rel_volume"] = relative_volume(op, op["k"].fillna(1.0), c["lookback"], pd.DatetimeIndex([s.date for s in ss]))
    e = op[(op["day_open"] > c["min_price"]) & (op["avg_volume"] >= c["min_avg_volume"]) & (op["atr"] > c["min_atr"])
           & (op["t"] >= pd.Timestamp(start)) & (op["t"] <= pd.Timestamp(end)) & op["rel_volume"].notna()]
    out = [rank(g, c) for _, g in e.groupby("t")]
    return pd.concat([x.assign(rank=np.arange(len(x)) + 1) for x in out], ignore_index=True)


def trade(o, h, l, cl, side: float, level: float, dist: float, worst: bool):
    """One stock from 9:35 to the close -> (entry bar, entry, exit bar, exit) or None."""
    o, h, l, cl = (np.asarray(x, float) for x in (o, h, l, cl))
    if side < 0:                                        # mirror, so that only longs need handling
        o, h, l, cl, level = -o, -l, -h, -cl, -level
    hit = np.flatnonzero(h >= level)
    if not len(hit):
        return None
    i = int(hit[0])
    entry = max(level, o[i])
    stop = entry - dist
    sure = entry == o[i]                                # in from the first print: the whole bar counts
    if (l[i] if (worst or sure) else cl[i]) <= stop:
        return i, side * entry, i, side * stop
    below = np.flatnonzero(l[i + 1:] <= stop)
    if len(below):
        j = i + 1 + int(below[0])
        return i, side * entry, j, side * min(stop, o[j])
    return i, side * entry, len(cl) - 1, side * cl[-1]


def simulate(cfg, pk: pd.DataFrame, c: dict) -> pd.DataFrame:
    cal, folder, rows = default_calendar(), D.folder(cfg, "parts", "min1"), []
    for t, g in pk.groupby("t"):
        s = cal.session(t)
        b = pd.read_parquet(folder / f"{t.date()}.parquet").sort_values("t")
        b = b[b["t"] >= s.open + pd.Timedelta(minutes=c["range_minutes"])]
        by = dict(tuple(b.groupby("symbol")))
        for r in g.itertuples():
            x = by.get(r.symbol)
            if x is None:
                continue
            for mode in ("best", "worst"):
                z = trade(x["open"], x["high"], x["low"], x["close"], r.side, r.level, c["stop_atr"] * r.atr, mode == "worst")
                if z:
                    rows.append((t, r.symbol, r.rank, r.rel_volume, r.side, r.level, r.atr, mode, z[1], z[3],
                                 x["t"].iloc[z[0]], x["t"].iloc[z[2]]))
    return pd.DataFrame(rows, columns=["t", "symbol", "rank", "rel_volume", "side", "level", "atr", "mode", "entry",
                                       "exit", "entry_time", "exit_time"])


def daily_returns(tr: pd.DataFrame, c: dict, sessions, commission=0.0, slip_bps=0.0, leverage=None, shorts=True) -> pd.Series:
    """Net return per session on equity; slip_bps is paid on each side."""
    x = tr if shorts else tr[tr["side"] > 0]
    q = shares(1.0, x["level"], x["atr"], c, leverage)
    pnl = q * (x["side"] * (x["exit"] - x["entry"]) - 2 * commission - (x["entry"] + x["exit"]) * slip_bps * 1e-4)
    return pnl.groupby(x["t"]).sum().reindex(sessions, fill_value=0.0)
