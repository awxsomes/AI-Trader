"""Turns strategy decisions into netted broker orders and books the fills.

Order of events for one decision:
  1. refuse if anything is unreconciled or the decision was already started;
  2. size targets from each strategy's own virtual equity, then the risk gate;
  3. net share changes across strategies, crossing opposite demand internally;
  4. write every order to the database BEFORE it is sent;
  5. send, poll, cancel what is left at the timeout, and book fills pro rata.
Positions that would flip sign are closed first and reopened in a second stage,
because the broker refuses a single order that crosses zero.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from qtp.backtesting.engine import target_quantities
from qtp.execution.broker import PREFIX, Broker, OrderState, Quote
from qtp.portfolio.ledger import Book, net_orders, split_shares
from qtp.risk.manager import AssetInfo, RiskEvent, RiskManager, toward_zero
from qtp.storage.db import Store
from qtp.strategies.base import BookState, Decision


class Blocked(RuntimeError):
    """Trading must not continue until a person has looked."""


OPEN = ("new", "sent", "unknown")


class Executor:
    def __init__(self, cfg, broker: Broker, store: Store, risk: RiskManager, costs, quotes, adv=None,
                 clock=lambda: pd.Timestamp.now(tz="UTC"), sleep=time.sleep, fill_timeout: float = 60.0, alert=print):
        self.cfg, self.broker, self.store, self.risk = cfg, broker, store, risk
        self.costs, self.quotes, self.adv = costs, quotes, adv or (lambda s: None)
        self.clock, self.sleep, self.timeout, self.alert = clock, sleep, fill_timeout, alert
        self.books: dict[str, Book] = {}
        self.ready = False

    # --- start-up and reconciliation ------------------------------------------
    def start(self, strategies: list[str]):
        acct = self.broker.account()
        if acct["status"] != "ACTIVE" or acct["trading_blocked"]:
            raise Blocked("the account is not active or trading is blocked")
        seen = self.store.get("account_id")
        if seen is None:
            self.store.put("account_id", acct["id"])
        elif seen != acct["id"]:
            raise Blocked("these ledgers belong to a different account")
        self.books = self.store.load_books()
        capital = min(acct["equity"], self.cfg["risk"]["capital_cap"])
        for sid in strategies:
            if sid not in self.books:
                b = Book(sid, round(capital * self.cfg["allocation"][sid], 2))
                self.books[sid] = b
                self.store.book_fills([b], [])
                self.store.put(f"initial_{sid}", b.cash)
        self.risk.restore(self.store.get("risk", {}))
        self.recover()
        self.reconcile()
        self.ready = True

    def recover(self):
        """Bring every order left open by an earlier run to a known end."""
        for o in self.store.rows(f"SELECT * FROM orders WHERE status IN ({','.join('?' * len(OPEN))})", *OPEN):
            st = self.broker.order(o["cid"])
            if st is None:
                if o["status"] == "new":                # written down but never sent
                    self.store.set_order(o["cid"], status="never_sent")
                    continue
                raise Blocked(f"order {o['cid']} is unknown to the broker; check the account")
            self._track(o["cid"], st, json.loads(o["demand"]))
        for d in self.store.rows("SELECT key FROM decisions WHERE status='started'"):
            self.store.end_decision(d["key"], "interrupted")
            self.store.log(f"decision {d['key']} was interrupted; it will not be repeated", "WARN")

    def managed(self) -> dict[str, float]:
        tot: dict[str, float] = {}
        for b in self.books.values():
            for s, q in b.positions.items():
                tot[s] = tot.get(s, 0.0) + q
        return {s: q for s, q in tot.items() if abs(q) > 1e-6}

    def reconcile(self):
        """Broker and virtual ledgers must agree exactly. Anything unknown blocks
        trading; nothing is closed or adopted."""
        have, want = self.broker.positions(), self.managed()
        bad = {s: (have.get(s, 0.0), want.get(s, 0.0)) for s in set(have) | set(want)
               if abs(have.get(s, 0.0) - want.get(s, 0.0)) > 1e-6}
        alien = [o for o in self.broker.open_orders() if not str(o.get("client_order_id", "")).startswith(PREFIX)]
        if bad or alien:
            self.ready = False
            text = "; ".join(f"{s}: broker {a:g}, ledger {b:g}" for s, (a, b) in sorted(bad.items())[:10])
            if alien:
                text += f"; {len(alien)} open orders from elsewhere"
            self.store.log("reconciliation failed: " + text, "ERROR")
            raise Blocked("reconciliation failed: " + text)

    # --- one decision ---------------------------------------------------------
    def equity(self, sid: str, prices) -> float:
        return self.books[sid].equity(prices)

    def execute(self, key: str, session, decisions: dict[str, Decision]) -> dict:
        if not self.ready:
            raise Blocked("executor has not been started or is unreconciled")
        now = self.clock()
        if not self.store.begin_decision(key):
            self.store.log(f"decision {key} already handled; skipped", "WARN")
            return {"status": "duplicate"}
        self.reconcile()
        for d in decisions.values():
            for sg in d.signals:
                self.store.add_signal(session, sg)
        syms = sorted({g.symbol for d in decisions.values() for g in d.signals}
                      | {s for b in self.books.values() for s in b.positions})
        q: dict[str, Quote] = self.quotes(syms) if syms else {}
        px = {s: x.mid for s, x in q.items() if x.ok}
        known = self.store.get("last_px", {})
        for b in self.books.values():                   # a missing quote must never block an exit
            for s in b.positions:
                if s not in px:
                    px[s] = known.get(s, b.avg_cost[s])
                    self._event(session, RiskEvent(b.strategy, "no_quote", "marked at the last known price", s))
        self.store.put("last_px", {**known, **px})
        self.risk.on_session(pd.Timestamp(session), {k: b.equity(px) for k, b in self.books.items()})

        targets, current = {}, {}
        for sid, dec in decisions.items():
            b = self.books[sid]
            eq = b.equity(px)
            for e in self.risk.on_equity(sid, eq):
                self._event(session, e)
            fresh = [g for g in dec.signals if g.expiry >= now]
            if len(fresh) < len(dec.signals):           # never act on a partial, late book
                self._event(session, RiskEvent(sid, "expired_signal", "decision skipped"))
                continue
            want = target_quantities(dec, BookState(eq, dict(b.positions)), px, whole=True)
            g = self.risk.gate(sid, eq, b.positions, want, px, {s: self._info(s, q.get(s), now) for s in want}, dec.atomic)
            for e in g.events:
                self._event(session, e)
            targets[sid], current[sid] = {s: float(np.trunc(v)) for s, v in g.targets.items()}, dict(b.positions)
        k, ev = self.risk.portfolio_scale(
            sum(b.equity(px) for b in self.books.values()),
            {**{i: b.positions for i, b in self.books.items()}, **targets}, px)
        for e in ev:
            self._event(session, e)
        if k < 1:
            targets = {i: {s: float(np.trunc(v * k)) for s, v in t.items()} for i, t in targets.items()}
        self._buying_power(session, targets, current, px)

        n, failed = 0, set()
        for stage in (1, 2):                            # 1: towards zero, 2: the rest
            deltas = {}
            for sid, t in targets.items():
                pos = self.books[sid].positions
                d = {}
                for s in set(t) | set(pos):
                    cur, tgt = pos.get(s, 0.0), t.get(s, 0.0)
                    if (sid, s) in failed:
                        continue
                    d[s] = (toward_zero(cur, tgt) if stage == 1 else tgt) - cur
                deltas[sid] = d
            before = {i: dict(self.books[i].positions) for i in deltas}
            n += self._stage(key, session, stage, deltas, px, now)
            if stage == 1:                              # an unfinished close must not be followed by an open
                failed = {(i, s) for i, d in deltas.items() for s, v in d.items() if v and abs(
                    self.books[i].positions.get(s, 0.0) - before[i].get(s, 0.0) - v) > 1e-9}
        self.store.put("risk", self.risk.snapshot())
        self.store.end_decision(key)
        self.reconcile()
        self.mark(session, px)
        return {"status": "done", "orders": n}

    def _info(self, s, quote: Quote | None, now) -> AssetInfo:
        a = self.broker.asset(s)
        return AssetInfo(tradable=bool(a.get("tradable")),
                         shortable=bool(a.get("shortable") and a.get("easy_to_borrow", True)), adv=self.adv(s),
                         spread_bps=quote.spread_bps if quote and quote.ok else math.inf,
                         quote_age=(now - quote.at).total_seconds() if quote else math.inf)

    def _buying_power(self, session, targets, current, px):
        add = sum(max(0.0, abs(q) - abs(current[i].get(s, 0.0))) * px.get(s, 0.0)
                  for i, t in targets.items() for s, q in t.items())
        bp = self.broker.account()["buying_power"]
        if add > bp:
            self._event(session, RiskEvent("portfolio", "buying_power", f"need {add:,.0f}, have {bp:,.0f}; no new risk"))
            for i, t in targets.items():
                for s in t:
                    t[s] = toward_zero(current[i].get(s, 0.0), t[s])

    def _stage(self, key, session, stage, deltas, px, now) -> int:
        sent = []
        have = self.managed()
        for o in net_orders(deltas):
            crossed = {i: c for i, c in o.crossed.items() if c}
            if crossed:                                 # internal transfer at the mid, no broker trade
                fills = []
                for i, c in crossed.items():
                    self.books[i].apply_fill(o.symbol, c, px[o.symbol])
                    fills.append(dict(session=str(session), strategy=i, symbol=o.symbol, qty=c, price=px[o.symbol],
                                      kind="internal_cross", cid=None, est_cost=0.0))
                self.store.book_fills(list(self.books.values()), fills)
            rest = {i: o.demand[i] - o.crossed[i] for i in o.demand if abs(o.demand[i] - o.crossed[i]) > 1e-9}
            qty = round(o.broker_qty)
            if not qty:
                continue
            # a netted order may still cross zero at the broker: split it there
            h, parts = round(have.get(o.symbol, 0.0)), [qty]
            if h * (h + qty) < 0:
                parts = [-h, h + qty]
            first = split_shares(parts[0], rest)
            shares = [first] if len(parts) == 1 else [first, {i: v - first.get(i, 0.0) for i, v in rest.items()}]
            for j, part in enumerate(parts):
                cid = f"{PREFIX}{hashlib.sha256(f'{key}|{o.symbol}|{stage}|{j}'.encode()).hexdigest()[:24]}"
                dem = {i: v for i, v in shares[j].items() if v}
                if not self.store.add_order(cid=cid, session=str(session), symbol=o.symbol, qty=part, status="new",
                                            demand=json.dumps(dem), ref_price=px[o.symbol]):
                    continue
                self.store.set_order(cid, status="sent")
                st = self.broker.submit(cid, o.symbol, part)
                self.risk.on_order_result(st.status not in ("rejected", "unknown"))
                if st.status == "unknown":
                    self.store.set_order(cid, status="unknown", message=st.message)
                    self.ready = False
                    raise Blocked(f"order {cid} for {o.symbol}: {st.message}")
                if len(parts) > 1:
                    self._track(cid, st, dem)           # the closing part must finish first
                    if not self.store.rows("SELECT 1 FROM orders WHERE cid=? AND status='filled'", cid):
                        break
                else:
                    sent.append((cid, st, dem))
                if self.risk.kill is not None and self.risk.kill.active and stage == 2:
                    break
        for cid, st, dem in sent:
            self._track(cid, st, dem)
        return len(sent)

    def _track(self, cid, st: OrderState, demand):
        """Poll one order to its end, booking fills as they arrive."""
        waited, canceled = 0.0, False
        while True:
            self._book(cid, st, demand)
            if st.done:
                break
            if waited >= self.timeout and not canceled:
                self.broker.cancel(cid)
                canceled = True
            if waited >= self.timeout + 30:
                self.ready = False
                raise Blocked(f"order {cid} did not finish after cancellation")
            self.sleep(1.0)
            waited += 1.0
            st = self.broker.order(cid) or st
        if st.status != "filled":
            o = self.store.rows("SELECT symbol, qty FROM orders WHERE cid=?", cid)[0]
            self.store.log(f"{o['symbol']} {o['qty']:g}: {st.status}, filled {st.filled:g} {st.message}", "WARN")

    def _book(self, cid, st: OrderState, demand):
        """Book only the part of a cumulative fill that is not yet booked."""
        o = self.store.rows("SELECT * FROM orders WHERE cid=?", cid)[0]
        new = st.filled - o["booked_qty"]
        upd = dict(status=st.status if st.done else "sent", broker_id=st.broker_id, filled=st.filled,
                   avg_price=st.avg_price, message=st.message)
        if abs(new) < 1e-9:
            self.store.set_order(cid, **upd)
            return
        value = st.filled * st.avg_price
        price = (value - o["booked_value"]) / new
        fills = []
        for i, q in split_shares(new, demand).items():
            self.books[i].apply_fill(o["symbol"], q, price)
            fills.append(dict(session=o["session"], strategy=i, symbol=o["symbol"], qty=q, price=price, kind="broker",
                              cid=cid, est_cost=self.costs.cost(o["symbol"], q, price)))
        self.store.book_fills(list(self.books.values()), fills, cid,
                              {**upd, "booked_qty": st.filled, "booked_value": value})

    def _event(self, session, e: RiskEvent):
        self.store.add_risk(session, e)
        self.alert(f"RISK {e.strategy} {e.rule} {e.symbol} {e.detail}")

    def mark(self, session, px):
        for i, b in self.books.items():
            if all(s in px for s in b.positions):
                g, n = b.exposure(px)
                est = self.store.rows("SELECT COALESCE(SUM(est_cost),0) c FROM fills WHERE strategy=?", i)[0]["c"]
                self.store.add_equity(session, i, equity=b.equity(px), cash=b.cash, gross=g, net=n,
                                      realized=b.realized, unrealized=b.unrealized(px), est_costs=est)

    # --- emergency stop -------------------------------------------------------
    def cancel_platform_orders(self) -> int:
        n = 0
        for o in self.broker.open_orders():
            cid = str(o.get("client_order_id", ""))
            if cid.startswith(PREFIX) and self.store.rows("SELECT 1 FROM orders WHERE cid=?", cid):
                self.broker.cancel(cid)
                n += 1
        return n
