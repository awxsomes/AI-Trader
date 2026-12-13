"""Strategy B: trade the final half hour on the prior-close-to-10:00 return."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.config import fingerprint
from qtp.data.calendar import default_calendar
from qtp.strategies.base import Decision, Signal, Strategy
from qtp.strategies.intraday_momentum.signal import HALF_HOUR, early_features, late_return, ols_nw

ENTRY_TTL = pd.Timedelta(minutes=5)


class IntradayMomentum(Strategy):
    id = "intraday_momentum"
    exec_panel = "min1"

    def __init__(self, cfg: dict, round_trip_cost: float = 0.0):
        self.c, self.round_trip = cfg["intraday_momentum"], round_trip_cost
        if self.c["rule"] not in ("sign", "regression", "always_long"):
            raise ValueError("unknown rule")
        if not 1 <= self.c["exit_minutes_before_close"] < 30:
            raise ValueError("exit must fall inside the final half hour")
        self.symbol = self.c["symbol"]
        self.data_delay = pd.Timedelta(minutes=cfg["data"]["sip_delay_minutes"])
        self.version = f"ols{self.c['lookback']}-{self.c['rule']}-{fingerprint(self.c)}"
        self.table: dict[pd.Timestamp, tuple | None] = {}       # completed sessions

    def tradable_session(self, s) -> bool:
        return self.c["trade_early_closes"] or not s.early_close

    def schedule(self, s):
        if not self.tradable_session(s):
            return []
        return [s.close - HALF_HOUR, self.must_be_flat(s)]

    def must_be_flat(self, s):
        return s.close - pd.Timedelta(minutes=self.c["exit_minutes_before_close"])

    def _history(self, view, j, s) -> pd.DataFrame:
        """Training rows from sessions strictly before s."""
        cal, n = default_calendar(), self.c["lookback"]
        i, rows = cal.dates.searchsorted(s.date) - 1, []
        starts = view.starts("min1")
        first = starts[0] if len(starts) else s.open
        while i > 0 and len(rows) < n and cal.opens[i] >= first:
            p = cal.at(i)
            if self.tradable_session(p):
                if p.date not in self.table:
                    e = early_features(view, j, p, cal.at(i - 1))
                    y = late_return(view, j, p) if e else np.nan
                    self.table[p.date] = (p.date, e.r_early, y, e.ex_date, e.volume, e.vol) \
                        if e and np.isfinite(y) else None
                if self.table[p.date]:
                    rows.append(self.table[p.date])
            i -= 1
        return pd.DataFrame(rows[::-1], columns=["date", "r_early", "r_late", "ex_date", "volume", "vol"])

    def decide(self, view, now, s, book):
        entry, flat = s.close - HALF_HOUR, self.must_be_flat(s)
        if now >= flat:
            return Decision([])
        if not entry <= now <= entry + ENTRY_TTL:
            return None                                     # never outside the window
        j = view.symbols("min1").index(self.symbol)
        cal = default_calendar()
        today = early_features(view, j, s, cal.previous(s.date))
        hist = self._history(view, j, s)
        if today is None or len(hist) < self.c["lookback"]:
            return Decision([], diagnostics={"skip": "data", "n": len(hist)})
        fit = ols_nw(hist["r_early"].to_numpy(), hist["r_late"].to_numpy())
        pred = fit.predict(today.r_early)
        diag = {"r_early": today.r_early, "pred": pred, "alpha": fit.alpha, "beta": fit.beta,
                "se_beta": fit.se_beta, "ex_date": today.ex_date,
                "rel_volume": today.volume / max(hist["volume"].tail(20).mean(), 1e-9), "early_vol": today.vol,
                "high_vol": bool(today.vol >= hist["vol"].median())}
        side = {"sign": np.sign(today.r_early), "regression": np.sign(pred), "always_long": 1.0}[self.c["rule"]]
        why = f"{self.c['rule']}: r_early={today.r_early:+.4%}, pred={pred:+.4%}"
        skip = None
        if self.c["rule"] == "regression" and self.c["no_trade_band"] and abs(pred) <= self.round_trip:
            skip = "inside cost band"
        elif side < 0 and not self.c["allow_short"]:
            skip = "long/cash variant"
        elif self.c["volume_filter"] and diag["rel_volume"] < 1:
            skip = "low relative volume"
        elif self.c["vol_filter"] and not diag["high_vol"]:
            skip = "low volatility"
        if skip or side == 0:
            return Decision([], diagnostics={**diag, "skip": skip or "flat"})
        vol = fit.late_vol * np.sqrt(252)
        w = float(side * min(self.c["max_weight"], self.c["vol_target"] / max(vol, 1e-6)))
        ev = view.ends("min1")[-1]
        return Decision([Signal(self.id, self.symbol, ev, now, why, self.version, entry + ENTRY_TTL,
                                target_weight=w, confidence=abs(pred) / max(fit.late_vol, 1e-9))], diagnostics=diag)
