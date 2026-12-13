"""Event-driven simulation. It drives the same Strategy objects and the same
RiskManager as the dry-run and paper runner; only the data and fills differ."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qtp.backtesting.costs import CostModel
from qtp.data.calendar import NY, default_calendar
from qtp.data.panel import MarketView, Panel
from qtp.portfolio.ledger import Book
from qtp.risk.manager import AssetInfo, RiskEvent, RiskManager
from qtp.strategies.base import BookState, Decision, Strategy


@dataclass
class Result:
    strategy: str
    daily: pd.DataFrame         # index: session date
    fills: pd.DataFrame
    closed: pd.DataFrame        # realised P&L of each reducing fill
    risk_events: pd.DataFrame
    diagnostics: list = field(default_factory=list)


def round_shares(q: float) -> float:
    return float(np.trunc(q + np.sign(q) * 0.5))


def target_quantities(dec: Decision, book: BookState, prices: dict[str, float], whole: bool) -> dict[str, float]:
    """Signals -> share targets. Shared by backtest, dry-run and paper."""
    out = {}
    for sg in dec.signals:
        px, cur = prices.get(sg.symbol), book.positions.get(sg.symbol, 0.0)
        if px is None or not np.isfinite(px) or px <= 0:
            out[sg.symbol] = cur                        # no price: never touch it
            continue
        q = sg.target_qty if sg.target_qty is not None else sg.target_weight * book.equity / px
        if q != 0 and abs(q - cur) * px < dec.band * book.equity:
            q = cur
        out[sg.symbol] = round_shares(q) if whole else q
    return out


class Backtester:
    def __init__(self, cfg, panels: dict[str, Panel], costs: CostModel, capital: float = 1_000_000.0,
                 whole_shares: bool = True, max_wait: pd.Timedelta = pd.Timedelta(minutes=30),
                 fail_rate: float = 0.0, seed: int = 0):
        self.panels, self.costs = panels, costs
        self.capital, self.whole, self.max_wait = capital, whole_shares, max_wait
        self.fail_rate, self.rng = fail_rate, np.random.default_rng(seed)
        # the dollar order cap is a live-account safeguard; scale it with capital
        self.cfg = {**cfg, "risk": {**cfg["risk"],
                                    "max_order_notional": max(cfg["risk"]["max_order_notional"], 2 * capital)}}

    def run(self, strat: Strategy, start, end) -> Result:
        cal, ep = default_calendar(), self.panels[strat.exec_panel]
        view, book = MarketView(self.panels), Book(strat.id, self.capital)
        risk, adv = RiskManager(self.cfg), self._adv(ep)
        opens, closes = ep.fields["open"], ep.fields["close"]
        last, done = np.full(len(ep.symbols), np.nan), 0
        fills, closed, daily, events, diags = [], [], [], [], []
        entry_time: dict[str, pd.Timestamp] = {}

        def prices(now):
            """Last known close of each symbol, from rows finished by `now`."""
            nonlocal last, done
            k = ep.rows_available(now)
            if k > done:
                for row in closes[max(done, k - 400):k]:
                    last = np.where(np.isfinite(row), row, last)
                done = k
            return dict(zip(ep.symbols, last))

        prev_eq = self.capital
        for s in cal.between(start, end):
            risk.on_session(s.date, {strat.id: prev_eq})
            c0, t0, peak_gross = book.costs, book.traded, 0.0
            for now in strat.schedule(s):
                view.now = now - strat.data_delay
                px = prices(now)
                eq = book.equity(px)
                events += [(now, e) for e in risk.on_equity(strat.id, eq)]
                state = BookState(eq, dict(book.positions))
                dec = strat.decide(view, now, s, state)
                if dec is None:
                    continue
                if dec.diagnostics:
                    diags.append({"time": now, **dec.diagnostics})
                dec.signals = [x for x in dec.signals if x.expiry >= now]
                q = target_quantities(dec, state, px, self.whole)
                g = risk.gate(strat.id, eq, book.positions, q, px,
                              {x: AssetInfo(adv=adv(x, now)) for x in q}, dec.atomic)
                events += [(now, e) for e in g.events]
                tgt = {x: (float(np.trunc(v)) if self.whole else v) for x, v in g.targets.items()}
                k = ep.first_start_at_or_after(now)
                limit = min([now + self.max_wait, *(x.expiry for x in dec.signals)])
                for x in sorted(set(tgt) | set(book.positions)):
                    was = book.positions.get(x, 0.0)
                    dq = tgt.get(x, 0.0) - was
                    if dq == 0:
                        continue
                    j, r, p = ep.col[x], k, np.nan
                    while r < len(ep.start) and ep.start[r] <= limit:
                        if np.isfinite(opens[r, j]):
                            p = float(opens[r, j])
                            break
                        r += 1
                    if not np.isfinite(p) or (self.fail_rate and self.rng.random() < self.fail_rate):
                        events.append((now, RiskEvent(strat.id, "failed_fill", "", x)))
                        continue
                    fee = self.costs.cost(x, dq, p)
                    pnl = book.apply_fill(x, dq, p, fee)
                    t = ep.start[r]
                    fills.append((t, now, s.date, x, dq, p, fee))
                    if was * dq < 0:
                        n = min(abs(dq), abs(was)) * p
                        closed.append((s.date, x, pnl - fee, n, (t - entry_time.get(x, t)) / pd.Timedelta(days=1)))
                    if was == 0 or was * book.positions.get(x, 0.0) < 0:
                        entry_time[x] = t
                if book.positions:
                    peak_gross = max(peak_gross, sum(abs(v) * (px[x] if np.isfinite(px[x]) else book.avg_cost[x])
                                                     for x, v in book.positions.items()))
            px = prices(s.close)
            if strat.must_be_flat(s) is not None and book.positions:
                # liquidation failed: force out at the close, at double cost, and flag it
                for x, v in list(book.positions.items()):
                    events.append((s.close, RiskEvent(strat.id, "forced_liquidation", "", x)))
                    book.apply_fill(x, -v, px[x], 2 * self.costs.cost(x, -v, px[x]))
            short = sum(min(0.0, v * px[x]) for x, v in book.positions.items())
            if short:
                book.charge(self.costs.borrow_per_day(short))
            eq = book.equity(px)
            g, n = book.exposure(px)
            cost = book.costs - c0
            daily.append((s.date, eq, eq / prev_eq - 1, (eq + cost) / prev_eq - 1, cost / prev_eq,
                          (book.traded - t0) / prev_eq, max(g, peak_gross) / prev_eq, n / prev_eq))
            prev_eq = eq
            if eq <= 0:
                break
        return Result(
            strat.id,
            pd.DataFrame(daily, columns=["date", "equity", "net", "gross", "cost", "turnover", "exposure",
                                         "net_exposure"]).set_index("date"),
            pd.DataFrame(fills, columns=["fill_time", "decision_time", "session", "symbol", "qty", "price", "cost"]),
            pd.DataFrame(closed, columns=["session", "symbol", "pnl", "notional", "holding_days"]),
            pd.DataFrame([(t, e.strategy, e.rule, e.symbol, e.detail) for t, e in events],
                         columns=["time", "strategy", "rule", "symbol", "detail"]), diags)

    @staticmethod
    def _adv(ep: Panel):
        """20-session average dollar volume, from completed sessions only."""
        day = np.asarray(ep.end.tz_convert(NY).normalize().tz_localize(None))
        dv = pd.DataFrame(ep.fields["close"] * ep.fields["volume"]).groupby(day).sum(min_count=1)
        arr, idx = dv.rolling(20, min_periods=5).mean().to_numpy(), pd.DatetimeIndex(dv.index)
        cache: dict = {}

        def get(sym, now):
            d = now.tz_convert(NY).normalize().tz_localize(None)
            if d not in cache:
                cache[d] = idx.searchsorted(d, side="left") - 1         # strictly before today
            i = cache[d]
            v = arr[i, ep.col[sym]] if i >= 0 else np.nan
            return float(v) if np.isfinite(v) else None
        return get
