"""Tables for reports/opening_range.md from the simulated trades."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.analytics.metrics import bootstrap_sharpe, max_drawdown, sharpe
from qtp.data.calendar import default_calendar
from qtp.strategies.opening_range import data as D
from qtp.strategies.opening_range.backtest import daily_returns


def half_spreads(api, trades: pd.DataFrame, n=400, seed=0) -> pd.Series:
    """Quoted half-spread in bps just after entry, for a random sample of trades."""
    x = trades[trades["mode"] == "best"].sample(n, random_state=seed)
    out = []
    for r in x.itertuples():
        a = r.entry_time + pd.Timedelta(seconds=30)
        q = [(v["ap"] - v["bp"]) / (v["ap"] + v["bp"]) * 1e4
             for v in api.quotes(r.symbol, a.isoformat().replace("+00:00", "Z"),
                                 (a + pd.Timedelta(seconds=20)).isoformat().replace("+00:00", "Z"), limit=200)
             if v["bp"] > 0 and v["ap"] >= v["bp"]]
        if q:
            out.append(float(np.median(q)))
    return pd.Series(out)


def table(tr: pd.DataFrame, c: dict, periods: dict, costs: dict, leverage=None) -> pd.DataFrame:
    rows = []
    for pn, (a, b) in periods.items():
        days = pd.DatetimeIndex([s.date for s in default_calendar().between(a, b)])
        for cn, kw in costs.items():
            for mode in ("best", "worst"):
                r = daily_returns(tr[(tr["mode"] == mode) & tr["t"].isin(days)], c, days, leverage=leverage, **kw)
                lo, hi = bootstrap_sharpe(r)
                rows.append(dict(period=pn, costs=cn, fills=mode, ann_return=r.mean() * 252, vol=r.std() * 252 ** .5,
                                 sharpe=sharpe(r), lo=lo, hi=hi, max_drawdown=max_drawdown(r)))
    return pd.DataFrame(rows)
