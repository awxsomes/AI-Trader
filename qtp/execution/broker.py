"""Broker interface with a simulated and a paper implementation."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from qtp.execution.alpaca_api import AlpacaError, AmbiguousSubmit, TradingAPI

PREFIX = "qtp-"
TERMINAL = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}


@dataclass
class OrderState:
    cid: str
    status: str
    filled: float               # signed
    avg_price: float | None
    broker_id: str | None = None
    message: str = ""

    @property
    def done(self) -> bool:
        return self.status in TERMINAL


@dataclass
class Quote:
    bid: float
    ask: float
    at: pd.Timestamp
    feed: str

    @property
    def ok(self) -> bool:
        return self.bid > 0 and self.ask >= self.bid

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self) -> float:
        return (self.ask - self.bid) / self.mid * 1e4


class Broker(Protocol):
    mode: str

    def account(self) -> dict: ...
    def positions(self) -> dict[str, float]: ...
    def open_orders(self) -> list[dict]: ...
    def asset(self, symbol: str) -> dict: ...
    def submit(self, cid: str, symbol: str, qty: float) -> OrderState: ...
    def order(self, cid: str) -> OrderState | None: ...
    def cancel(self, cid: str) -> None: ...


class SimBroker:
    """Used by dry-run. It has no network access, so it cannot place an order.
    Fills are simulated at the quote's far side. Holdings live in the Store."""
    mode = "dry-run"

    def __init__(self, store, quotes, equity: float = 100_000.0):
        self.store, self.quotes = store, quotes
        self.pos = store.get("sim_positions", {})
        self.ords = store.get("sim_orders", {})
        self._equity = equity

    def account(self):
        return {"equity": self._equity, "buying_power": 2 * self._equity, "status": "ACTIVE", "id": "simulated",
                "trading_blocked": False, "shorting_enabled": True}

    def positions(self):
        return {k: v for k, v in self.pos.items() if v}

    def open_orders(self):
        return []

    def asset(self, symbol):
        return {"tradable": True, "shortable": True, "easy_to_borrow": True}

    def submit(self, cid, symbol, qty):
        if cid in self.ords:
            return self.order(cid)
        q = self.quotes([symbol]).get(symbol)
        if q is None or not q.ok:
            st = {"status": "rejected", "filled": 0.0, "avg_price": None, "message": "no quote"}
        else:
            st = {"status": "filled", "filled": qty, "avg_price": q.ask if qty > 0 else q.bid, "message": "simulated"}
            self.pos[symbol] = self.pos.get(symbol, 0.0) + qty
        self.ords[cid] = st
        self.store.put("sim_positions", self.pos)
        self.store.put("sim_orders", self.ords)
        return self.order(cid)

    def order(self, cid):
        s = self.ords.get(cid)
        return None if s is None else OrderState(cid, s["status"], s["filled"], s["avg_price"], None, s["message"])

    def cancel(self, cid):
        pass


class AlpacaPaperBroker:
    """Whole-share DAY market orders on the paper endpoint. Assets are read raw."""
    mode = "paper"

    def __init__(self, api: TradingAPI, sleep=time.sleep):
        self.api, self.sleep, self._assets = api, sleep, {}

    def account(self):
        a = self.api.account()
        return {"equity": float(a["equity"]), "buying_power": float(a["buying_power"]), "status": a["status"],
                "id": a["account_number"], "trading_blocked": a.get("trading_blocked") or a.get("account_blocked"),
                "shorting_enabled": a.get("shorting_enabled", False)}

    def positions(self):
        return {p["symbol"]: float(p["qty"]) for p in self.api.positions()}

    def open_orders(self):
        return self.api.orders("open")

    def asset(self, symbol):
        if symbol not in self._assets:
            try:
                self._assets[symbol] = self.api.asset(symbol)
            except AlpacaError as e:
                if e.status != 404:
                    raise
                self._assets[symbol] = {"tradable": False, "shortable": False}
        return self._assets[symbol]

    @staticmethod
    def _state(o: dict) -> OrderState:
        sign = 1 if o["side"] == "buy" else -1
        return OrderState(o["client_order_id"], o["status"], sign * float(o.get("filled_qty") or 0),
                          float(o["filled_avg_price"]) if o.get("filled_avg_price") else None, o["id"])

    def submit(self, cid, symbol, qty):
        if qty != int(qty) or qty == 0:
            raise ValueError("orders must be a non-zero whole number of shares")
        if not cid.startswith(PREFIX):
            raise ValueError("client order ID must carry the platform prefix")
        body = {"symbol": symbol, "qty": str(int(abs(qty))), "side": "buy" if qty > 0 else "sell", "type": "market",
                "time_in_force": "day", "client_order_id": cid}
        try:
            return self._state(self.api.submit(body))
        except AmbiguousSubmit:
            # Never resend: look the order up by the ID we gave it.
            for k in range(4):
                self.sleep(1 + 2 * k)
                o = self.api.order_by_client_id(cid)
                if o:
                    return self._state(o)
            return OrderState(cid, "unknown", 0.0, None, None, "submission outcome unknown")
        except AlpacaError as e:
            if e.status == 422 and "client_order_id" in str(e):     # duplicate: it already exists
                o = self.api.order_by_client_id(cid)
                if o:
                    return self._state(o)
            return OrderState(cid, "rejected", 0.0, None, None, str(e))

    def order(self, cid):
        o = self.api.order_by_client_id(cid)
        return self._state(o) if o else None

    def cancel(self, cid):
        o = self.api.order_by_client_id(cid)
        if o and o["status"] not in TERMINAL:
            try:
                self.api.cancel(o["id"])
            except AlpacaError as e:
                if e.status not in (404, 422):          # already finished
                    raise
