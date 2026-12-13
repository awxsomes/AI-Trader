"""Data feeds behind the runner: live Alpaca data, or a replay of cached history.
Both hand the strategies the same panels that the backtester uses."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.config import var_dir
from qtp.data.acquire import _regular_hours, daily_panel, fetch_bars, intraday_panel
from qtp.data.calendar import NY, default_calendar
from qtp.data.load import adjustment_panel, deep_momentum_panels, intraday_panels, statarb_panels
from qtp.data.panel import MarketView, Panel
from qtp.data.quality import DataQualityError, check_long_bars, require_fresh
from qtp.execution.broker import Quote

DM, IM, SA = "deep_momentum", "intraday_momentum", "statistical_arbitrage"


def average_dollar_volume(p: Panel, now) -> dict[str, float]:
    k = p.rows_available(now)
    day = np.asarray(p.end[:k].tz_convert(NY).normalize().tz_localize(None))
    dv = pd.DataFrame(p.fields["close"][:k] * p.fields["volume"][:k], columns=p.symbols).groupby(day).sum(min_count=1)
    return dv.tail(20).mean().dropna().to_dict()


class ReplayFeed:
    """Cached history at a simulated time. Quotes are the opening trade of the
    current bar with the cost model's spread around it."""
    feed = "replay"

    def __init__(self, cfg, strategies, costs, clock):
        self.cfg, self.costs, self.clock, self.panels = cfg, costs, clock, {}
        if IM in strategies:
            self.panels[IM] = intraday_panels(cfg)
        if SA in strategies:
            self.panels[SA] = statarb_panels(cfg)
        if DM in strategies:
            self.panels[DM] = deep_momentum_panels(cfg)
        self._adv: dict[str, float] = {}

    def prepare(self, session):
        for ps in self.panels.values():
            main = ps.get("min15") or ps["daily"]
            self._adv.update(average_dollar_volume(main, session.open))

    def view(self, sid, now, delay) -> MarketView:
        return MarketView(self.panels[sid], now - delay)

    def adv(self, s):
        return self._adv.get(s)

    def quotes(self, symbols) -> dict[str, Quote]:
        now, out = self.clock(), {}
        for ps in self.panels.values():
            for name, step in (("min1", 1), ("min15", 15), ("daily", 400)):
                p = ps.get(name)
                if p is None:
                    continue
                k = int(np.searchsorted(p._start_ns, now.as_unit("ns").value, side="right")) - 1
                if k < 0 or now - p.start[k] > pd.Timedelta(minutes=step):
                    continue
                for s in symbols:
                    if s in p.col and s not in out and "open" in p.fields and np.isfinite(p.fields["open"][k, p.col[s]]):
                        x, h = float(p.fields["open"][k, p.col[s]]), self.costs.half_spread(s) * 1e-4
                        out[s] = Quote(x * (1 - h), x * (1 + h), now, "replay")
        return out


class LiveFeed:
    """SIP history (at least 16 minutes old) for signals, IEX quotes for pricing.
    The two are kept apart: no IEX bar ever enters a signal."""

    def __init__(self, cfg, strategies, api, universe, clock, log=print):
        self.cfg, self.sids, self.api, self.uni, self.clock, self.log = cfg, strategies, api, universe, clock, log
        self.feed = cfg["data"]["live_quote_feed"]
        self.hist = cfg["data"]["history_feed"]
        self.lag = pd.Timedelta(minutes=cfg["data"]["sip_delay_minutes"])
        self.long: dict[str, pd.DataFrame] = {}
        self.panels: dict[str, dict[str, Panel]] = {}
        self._adv: dict[str, float] = {}

    @staticmethod
    def _iso(t):
        return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    def _daily(self, symbols, start, adj):
        df = fetch_bars(self.api, symbols, "1Day", self._iso(start), self._iso(self.clock() - self.lag), self.hist, adj)
        df["t"] = pd.DatetimeIndex(df["t"]).tz_convert(NY).normalize().tz_localize(None)
        return check_long_bars(df)["clean"]

    def _bars(self, key, symbols, minutes, start, adj, cache=False):
        """Fetch only what is missing since the last call (or the disk cache)."""
        f = var_dir(self.cfg, "live") / f"{key}.parquet"
        if key not in self.long:
            self.long[key] = pd.read_parquet(f) if cache and f.exists() else pd.DataFrame()
        old = self.long[key]
        if len(old):
            start = max(start, old["t"].max() - pd.Timedelta(minutes=2 * minutes))
        end = self.clock() - self.lag
        if end > start:
            new = pd.concat([fetch_bars(self.api, symbols[k:k + 30], f"{minutes}Min", self._iso(start), self._iso(end),
                                        self.hist, adj) for k in range(0, len(symbols), 30)], ignore_index=True)
            new = _regular_hours(new, default_calendar(), minutes)
            # SIP bars are final once older than the delay; drop any still forming
            new = new[new["t"] + pd.Timedelta(minutes=minutes) <= end]
            self.long[key] = check_long_bars(pd.concat([old, new], ignore_index=True))["clean"]
            if cache:
                self.long[key].to_parquet(f, index=False)
        return self.long[key]

    def prepare(self, s):
        """Before the open: full refresh, because splits and dividends overnight
        change the adjusted history."""
        prev = default_calendar().previous(s.date)
        if DM in self.sids:
            syms = self.cfg[DM]["universe"]
            df = self._daily(syms, s.open - pd.Timedelta(days=2300), "all")
            p = daily_panel(df, {"symbols": syms, "source": "alpaca", "feed": self.hist}, syms, self.clock())
            require_fresh(p.end[-1], prev.close, "daily bars")
            ok = np.isfinite(p.fields["close"][-1]).mean()
            if ok < 0.95:
                raise DataQualityError(f"only {ok:.0%} of the ETF universe has a bar for {prev.date.date()}")
            self.panels[DM] = {"daily": p}
            self._adv.update(average_dollar_volume(p, s.open))
        if IM in self.sids:
            self._intraday(s, prev)
        if SA in self.sids:
            self.long.pop("min15", None)
            self._statarb(s, prev.close)

    def _intraday(self, s, expected):
        c = self.cfg[IM]
        start = s.open - pd.Timedelta(days=int(c["lookback"] * 1.55) + 30)
        raw, adj = (self._daily([c["symbol"]], start, a) for a in ("raw", "all"))
        daily = adjustment_panel(raw, adj, {"symbols": [c["symbol"]]}, [c["symbol"]])
        mn = intraday_panel(self._bars(f"min1_{c['symbol']}", [c["symbol"]], 1, start, "raw", cache=True),
                            {"feed": self.hist}, 1, [c["symbol"]])
        require_fresh(daily.end[-1], expected.close, "daily close")
        self.panels[IM] = {"min1": mn, "daily": daily}
        self._adv.update(average_dollar_volume(daily, s.open))

    def _statarb(self, s, need):
        syms = self.uni + [e for e in self.cfg[SA]["hedge_etfs"] if e not in self.uni]
        days = int((self.cfg[SA]["window_days"] + 8) * 1.5)
        p = intraday_panel(self._bars("min15", syms, 15, s.open - pd.Timedelta(days=days), "all"),
                           {"feed": self.hist}, 15, syms)
        last = np.flatnonzero(np.isfinite(p.fields["close"]).mean(1) > 0.9)
        if not len(last):
            raise DataQualityError("no complete 15-minute bars")
        require_fresh(p.end[last[-1]], need, "15-minute bars")
        self.panels[SA] = {"min15": p}
        if not any(x in self._adv for x in self.uni):
            self._adv.update(average_dollar_volume(p, s.open))

    def view(self, sid, now, delay) -> MarketView:
        """Refresh intraday data, then expose only what is old enough."""
        s = default_calendar().next_after(now)
        if sid == SA:
            step = pd.Timedelta(minutes=15)
            n = int((now - delay - s.open) / step)
            self._statarb(s, s.open + n * step if n > 0 else default_calendar().previous(s.date).close)
        elif sid == IM and now - delay >= s.open + pd.Timedelta(minutes=30):
            self._intraday(s, default_calendar().previous(s.date))
        return MarketView(self.panels[sid], now - delay)

    def adv(self, symbol):
        return self._adv.get(symbol)

    def quotes(self, symbols) -> dict[str, Quote]:
        out = {}
        for k in range(0, len(symbols), 100):
            for s, q in self.api.latest_quotes(symbols[k:k + 100], self.feed).items():
                out[s] = Quote(float(q["bp"]), float(q["ap"]), pd.Timestamp(q["t"]), self.feed)
        return out
