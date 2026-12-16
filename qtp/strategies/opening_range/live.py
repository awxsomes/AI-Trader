"""One live session of the opening range breakout: dry-run or Alpaca paper.

Before the open: consolidated daily history gives the eligible stocks and their
ATR, and IEX history their normal opening volume (the free plan has no real-time
consolidated data). After the opening range: rank, then send each stock a stop
entry with an attached stop loss. Both rest at the broker, so a position stays
protected if this computer stops. Two minutes before the close everything is
cancelled and closed. Every order is written to the ledger before it is sent,
and a session's entries are never sent twice.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from qtp.data.calendar import NY, default_calendar
from qtp.execution.alpaca_api import AlpacaError, AmbiguousSubmit
from qtp.execution.executor import Blocked
from qtp.risk.manager import RiskEvent
from qtp.strategies.opening_range import data as D
from qtp.strategies.opening_range.signal import rank, relative_volume, shares

SID, PREFIX = "opening_range", "qtp-orb-"
EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"}
DEAD = {"canceled", "expired", "rejected", "done_for_day", "replaced"}


def iso(t):
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def entry_body(cid, symbol, side, qty, level, dist) -> dict:
    """Stop entry that arms a stop loss when it fills."""
    buy = side > 0
    return {"symbol": symbol, "qty": str(int(qty)), "side": "buy" if buy else "sell", "type": "stop",
            "stop_price": f"{level:.2f}", "time_in_force": "day", "client_order_id": cid, "order_class": "oto",
            "stop_loss": {"stop_price": f"{level - side * max(dist, 0.01):.2f}"}}


class Session:
    def __init__(self, c, data, trading, store, kill, clock, paper: bool, capital=100_000.0, log=print):
        self.c, self.data, self.api, self.store, self.kill = c, data, trading, store, kill
        self.clock, self.paper, self.capital, self._log = clock, paper, capital, log

    # --- helpers ---------------------------------------------------------------
    def say(self, msg, level="INFO"):
        self.store.log(msg, level)
        self._log(f"[{self.clock().tz_convert(NY):%Y-%m-%d %H:%M:%S} ET] {msg}")

    def alert(self, s, rule, detail, symbol=""):
        self.store.add_risk(s.date.date(), RiskEvent(SID, rule, detail, symbol))
        self.say(f"ALERT {rule} {symbol} {detail}", "ERROR")

    def wait(self, t, step=30.0):
        while self.clock() < t:
            self.clock.sleep(max(0.05, min(step, (t - self.clock()).total_seconds())))

    @staticmethod
    def cid(s, symbol, what):
        return PREFIX + hashlib.sha256(f"{s.date.date()}|{symbol}|{what}".encode()).hexdigest()[:24]

    # --- start-up --------------------------------------------------------------
    def preflight(self, s) -> float:
        """Equity to size from. Refuses an account that holds anything unknown."""
        if not self.paper:
            return self.capital
        a = self.api.account()
        if a["status"] != "ACTIVE" or a.get("trading_blocked") or a.get("account_blocked"):
            raise Blocked("the account is not active or trading is blocked")
        seen = self.store.get("account_id")
        if seen is None:
            self.store.put("account_id", a["account_number"])
        elif seen != a["account_number"]:
            raise Blocked("this ledger belongs to a different account")
        mine = {r["symbol"] for r in self.store.rows("SELECT DISTINCT symbol FROM orders")}
        alien = [p["symbol"] for p in self.api.positions() if p["symbol"] not in mine]
        alien += [o["symbol"] for o in self.api.orders("open") if o["symbol"] not in mine]
        if alien:
            raise Blocked(f"the account holds positions or orders from elsewhere: {', '.join(sorted(set(alien))[:10])}")
        eq = float(a["equity"])
        peak = max(self.store.get("peak", eq), eq)
        self.store.put("peak", peak)
        if eq < peak * (1 - self.c["max_drawdown"]):
            self.kill.trip(f"opening range: {eq / peak - 1:.1%} from its peak")
        return min(eq, self.capital)

    def prepare(self, s) -> pd.DataFrame:
        """Eligible stocks with ATR and normal opening volume, from earlier sessions only."""
        n, cal = self.c["lookback"], default_calendar()
        i = cal.dates.get_loc(s.date)
        days = [cal.at(k) for k in range(i - n - 6, i)]
        assets = self.api.call("GET", "/v2/assets", params={"status": "active", "asset_class": "us_equity"})
        self.assets = {a["symbol"]: a for a in assets if a["exchange"] in EXCHANGES and a.get("tradable")}
        names = sorted(self.assets)
        end = iso(min(days[-1].close + pd.Timedelta(hours=5), self.clock() - pd.Timedelta(minutes=16)))
        df = pd.concat([D._bars(self.data, names[k:k + 1000], "1Day", iso(days[0].open - pd.Timedelta(hours=10)), end,
                                "sip", "split") for k in range(0, len(names), 1000)], ignore_index=True)
        df["t"] = pd.DatetimeIndex(df["t"]).tz_convert(NY).normalize().tz_localize(None)
        last = df["t"].max()
        if last != days[-1].date:
            raise RuntimeError(f"daily bars end on {last.date()}, expected {days[-1].date.date()}")
        today = df[df["t"] == last].assign(t=s.date)            # a row for today; only earlier rows reach its values
        f = D.features(*[pd.concat([df, today], ignore_index=True)] * 2, n)
        f = f[(f["t"] == s.date) & (f["avg_volume"] >= self.c["min_avg_volume"]) & (f["atr"] > self.c["min_atr"])]
        syms = sorted(f["symbol"])
        hist = [self._opening(d, syms) for d in days[-n:]]
        self.hist = pd.concat(hist, ignore_index=True)
        self.sessions = pd.DatetimeIndex([d.date for d in days[-n:]] + [s.date])
        self.say(f"{len(names)} listed stocks, {len(syms)} eligible, history to {last.date()}")
        return f.set_index("symbol")

    def _opening(self, s, syms) -> pd.DataFrame:
        m = self.c["range_minutes"]
        b = pd.concat([D._bars(self.data, syms[k:k + D.MAX_SYMBOLS], f"{m}Min", iso(s.open),
                               iso(s.open + pd.Timedelta(seconds=60 * m - 1)), self.c["live_feed"], "split")
                       for k in range(0, len(syms), D.MAX_SYMBOLS)], ignore_index=True)
        return b.assign(t=s.date)

    def select(self, s, f: pd.DataFrame) -> pd.DataFrame:
        now = self._opening(s, sorted(f.index))
        if len(now) < 0.5 * len(f):
            raise RuntimeError(f"only {len(now)} of {len(f)} opening ranges arrived")
        op = pd.concat([self.hist, now], ignore_index=True)
        op["rel_volume"] = relative_volume(op, None, self.c["lookback"], self.sessions)
        d = op[op["t"] == s.date].assign(atr=lambda x: x["symbol"].map(f["atr"]))
        return rank(d[d["open"] > self.c["min_price"]], self.c)

    # --- orders ----------------------------------------------------------------
    def _send(self, s, cid, symbol, qty, body, ref) -> bool:
        if not self.store.add_order(cid=cid, session=str(s.date.date()), symbol=symbol, qty=qty, status="new",
                                    demand="{}", ref_price=ref):
            return False
        if not self.paper:
            self.store.set_order(cid, status="dry-run")
            return True
        try:
            o = self.api.submit(body)
        except AmbiguousSubmit:                                 # never resent; look it up instead
            o = None
            for k in range(4):
                self.clock.sleep(1 + 2 * k)
                o = self.api.order_by_client_id(cid)
                if o:
                    break
            if not o:
                self.store.set_order(cid, status="unknown")
                self.alert(s, "unknown_order", "no answer from the broker; not resent", symbol)
                return False
        except AlpacaError as e:
            self.store.set_order(cid, status="rejected", message=str(e))
            self.alert(s, "rejected", str(e), symbol)
            return False
        self.store.set_order(cid, status="sent", broker_id=o["id"])
        return True

    def enter(self, s, picks: pd.DataFrame, equity: float) -> int:
        n = 0
        for r in picks.itertuples():
            a = self.assets.get(r.symbol, {})
            q = math.floor(shares(equity, r.level, r.atr, self.c, self.c["live_leverage"]))
            if r.side < 0 and not (a.get("shortable") and a.get("easy_to_borrow")):
                self.alert(s, "not_shortable", "skipped", r.symbol)
            elif q < 1:
                self.alert(s, "too_small", "less than one share", r.symbol)
            else:
                dist = self.c["stop_atr"] * r.atr
                cid = self.cid(s, r.symbol, "entry")
                ok = self._send(s, cid, r.symbol, r.side * q, entry_body(cid, r.symbol, r.side, q, r.level, dist), r.level)
                n += ok
                if ok:
                    self.say(f"{'BUY' if r.side > 0 else 'SELL'} {q} {r.symbol} at stop {r.level:.2f}, loss limit "
                             f"{dist:.2f}, relative volume {r.rel_volume:.1f}")
        return n

    def _mine(self) -> set:
        return {r["symbol"] for r in self.store.rows("SELECT DISTINCT symbol FROM orders WHERE cid LIKE ?", PREFIX + "%")}

    def cancel_entries(self):
        """Unfilled entries only: the stop losses of open positions stay in force."""
        for o in self.api.orders("open"):
            if str(o.get("client_order_id", "")).startswith(PREFIX) and float(o.get("filled_qty") or 0) == 0:
                self.api.cancel(o["id"])

    def flatten(self, s, until) -> bool:
        """Cancel everything and close every position of this ledger, retrying until `until`."""
        k = 0
        while True:
            k += 1
            mine = self._mine()
            closing = set()                                     # never a second exit while one is working
            for o in self.api.orders("open"):
                if str(o.get("client_order_id", "")).startswith(PREFIX + "x"):
                    closing.add(o["symbol"])
                elif o["symbol"] in mine:
                    try:
                        self.api.cancel(o["id"])
                    except AlpacaError:
                        pass                                    # filled or cancelled in the meantime
            self.clock.sleep(2)
            left = [p for p in self.api.positions() if p["symbol"] in mine]
            if not left:
                return True
            if k > 1 and self.clock() >= until:
                for p in left:
                    self.alert(s, "NOT_FLAT", f"still holding {p['qty']}; act by hand", p["symbol"])
                return False
            for p in left:
                if p["symbol"] in closing:
                    continue
                q = float(p["qty"])
                cid = PREFIX + "x" + self.cid(s, p["symbol"], f"exit{k}|{self.clock().isoformat()}")[len(PREFIX):]
                self._send(s, cid, p["symbol"], -q, {
                    "symbol": p["symbol"], "qty": str(int(abs(q))), "side": "sell" if q > 0 else "buy", "type": "market",
                    "time_in_force": "day", "client_order_id": cid}, None)
            self.clock.sleep(5)

    def record(self, s):
        """Copy fills from the broker into the ledger."""
        got = self.api.call("GET", "/v2/orders", params={"status": "all", "limit": 500, "nested": "true",
                                                         "after": iso(s.open - pd.Timedelta(hours=1))})
        mine = {r["cid"] for r in self.store.rows("SELECT cid FROM orders")}
        have = {r["cid"] for r in self.store.rows("SELECT cid FROM fills")}
        fills, trades = [], 0
        for o in got:
            if o["client_order_id"] not in mine:
                continue
            trades += float(o.get("filled_qty") or 0) > 0 and not o["client_order_id"].startswith(PREFIX + "x")
            for x, kind in [(o, "broker")] + [(y, "stop_loss") for y in o.get("legs") or []]:
                q = float(x.get("filled_qty") or 0) * (1 if x["side"] == "buy" else -1)
                if x is o:
                    self.store.set_order(x["client_order_id"], status=x["status"], filled=q,
                                         avg_price=float(x["filled_avg_price"]) if x.get("filled_avg_price") else None)
                if q and x["client_order_id"] not in have:
                    fills.append(dict(session=str(s.date.date()), strategy=SID, symbol=x["symbol"], qty=q,
                                      price=float(x["filled_avg_price"]), kind=kind, cid=x["client_order_id"], est_cost=0.0))
        self.store.book_fills([], fills)
        eq = float(self.api.account()["equity"])
        self.store.add_equity(s.date.date(), SID, equity=eq, cash=None, gross=0.0, net=0.0, realized=None,
                              unrealized=None, est_costs=0.0)
        self.say(f"session finished: {trades} trades, equity {eq:,.2f}")

    # --- the session -----------------------------------------------------------
    def run(self, s):
        ready = s.open + pd.Timedelta(minutes=self.c["range_minutes"])
        flat = s.close - pd.Timedelta(minutes=self.c["exit_minutes_before_close"])
        self.say(f"session {s.date.date()} ({'paper' if self.paper else 'dry-run'}, ranges from {self.c['live_feed']})")
        equity, key = self.preflight(s), f"{s.date.date()}|entries"
        started = bool(self.store.rows("SELECT 1 FROM decisions WHERE key=?", key))
        if self.paper and not started and any(p["symbol"] in self._mine() for p in self.api.positions()):
            self.alert(s, "leftover", "closing positions left from an earlier session")
            self.wait(s.open + pd.Timedelta(seconds=5))
            self.flatten(s, s.close)
        if started:
            self.say("entries were already handled today; watching only")
        else:
            self._entries(s, ready, equity, key)
        if not self.paper:
            return self.say("dry-run finished; no order was sent")
        stopped = False
        while self.clock() < flat:
            if self.kill.active and not stopped:
                self.alert(s, "kill_switch", "unfilled entries cancelled; stop losses stay")
                self.cancel_entries()
                stopped = True
            self.clock.sleep(min(10.0, max(0.05, (flat - self.clock()).total_seconds())))
        self.flatten(s, s.close)
        self.record(s)

    def _entries(self, s, ready, equity, key):
        try:
            f = self.prepare(s)
            self.wait(ready + pd.Timedelta(seconds=self.c["bar_wait_seconds"]), 5.0)
            late = (self.clock() - ready).total_seconds()
            if late > self.c["latest_entry_seconds"]:
                return self.alert(s, "late", f"{late:.0f} s after the opening range; no entries today")
            if self.kill.active:
                return self.alert(s, "kill_switch", "no entries: " + self.kill.reason())
            picks = self.select(s, f)
        except (AlpacaError, RuntimeError) as e:
            if isinstance(e, Blocked):
                raise
            return self.alert(s, "blocked", f"{type(e).__name__}: {e}; no entries today")
        if self.store.begin_decision(key):
            n = self.enter(s, picks, equity)
            self.store.end_decision(key)
            self.say(f"{n} of {len(picks)} entry orders {'sent' if self.paper else 'planned'}")


def run(c, data, trading, store, kill, clock, paper, sessions=None, log=print):
    n = 0
    while sessions is None or n < sessions:
        s = default_calendar().next_after(clock())
        x = Session(c, data, trading, store, kill, clock, paper, c["capital_cap"], log)
        wake = s.open - pd.Timedelta(minutes=25)
        if clock() < wake:
            x.say(f"waiting for {s.date.date()}")
        x.wait(wake, 60.0)
        x.run(s)
        x.wait(s.close, 60.0)
        n += 1
