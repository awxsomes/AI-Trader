"""Alpaca REST access, PAPER ONLY.

Refactored from the archived client (archive/.../patterns/pattern_trade.py and
live/paper_trade.py). Behaviour kept on purpose: raw JSON rather than strict
models (an unknown exchange code once broke the typed client), reads retried,
order submission never blindly retried.

Two separate roles:
  * TradingAPI  - account, positions, orders. Each strategy has its own account
    and key pair (QTP_DM_*, QTP_IM_*, QTP_SA_*, QTP_ORB_*) and never falls back to another.
  * DataAPI     - read-only market data. The strategy's own keys, else any other
    working pair, and as a last resort the PATTERN_ALPACA_* pair, which is never accepted for trading here because
    that account belongs to another program.
"""
from __future__ import annotations

import os
import threading
import time

import requests

PAPER_URL = "https://paper-api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"
STRATEGY_PAIRS = {s: (f"QTP_{a}_ALPACA_API_KEY", f"QTP_{a}_ALPACA_SECRET_KEY") for s, a in
                  (("deep_momentum", "DM"), ("intraday_momentum", "IM"), ("statistical_arbitrage", "SA"),
                   ("opening_range", "ORB"))}
DATA_PAIRS = [*STRATEGY_PAIRS.values(), ("QTP_ALPACA_API_KEY", "QTP_ALPACA_SECRET_KEY"),
              ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"), ("PATTERN_ALPACA_API_KEY", "PATTERN_ALPACA_SECRET_KEY")]


class AlpacaError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"Alpaca {status}: {message}")
        self.status = status


class AmbiguousSubmit(AlpacaError):
    """The order may or may not have reached the broker."""


class LiveTradingRefused(RuntimeError):
    pass


def assert_paper(url: str, key: str | None = None):
    """Refuse anything that is not recognisably the paper environment."""
    if url.rstrip("/") != PAPER_URL:
        raise LiveTradingRefused(f"only {PAPER_URL} is allowed")
    if key is not None and not key.startswith("PK"):
        raise LiveTradingRefused("API key is not a paper key (paper key IDs start with PK)")
    for var in ("APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_API_BASE_URL", "QTP_ALPACA_BASE_URL"):
        v = os.environ.get(var, "")
        if v and "paper-api" not in v:
            raise LiveTradingRefused(f"{var} points at a non-paper endpoint")
    if os.environ.get("ALPACA_PAPER", "1").lower() in ("0", "false", "no"):
        raise LiveTradingRefused("ALPACA_PAPER is set to a live value")


class _Throttle:
    """Spaces calls to stay below the plan's limit (200 requests a minute)."""

    def __init__(self, per_minute: float = 180):
        self.gap, self.next, self.lock = 60.0 / per_minute, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.gap
        if delay:
            time.sleep(delay)


class _Rest:
    def __init__(self, base: str, key: str, secret: str, session=None, sleep=time.sleep):
        self.base, self.sleep = base, sleep
        self.http = session or requests.Session()
        self._h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.throttle = _Throttle()

    def __repr__(self):
        return f"<{type(self).__name__} {self.base}>"       # never shows keys

    def call(self, method: str, path: str, params=None, json=None, tries: int = 5):
        safe = method in ("GET", "DELETE")
        for k in range(tries):
            self.throttle.wait()
            try:
                r = self.http.request(method, self.base + path, params=params, json=json,
                                      headers=self._h, timeout=30)
            except requests.RequestException as e:
                if not safe:
                    raise AmbiguousSubmit(None, type(e).__name__) from None
                if k == tries - 1:
                    raise AlpacaError(None, type(e).__name__) from None
                self.sleep(min(30, 2 ** k))
                continue
            if r.status_code == 429 and k < tries - 1:      # refused, so safe to repeat
                try:
                    hint = float(r.headers.get("Retry-After") or 0)
                except ValueError:
                    hint = 0.0
                self.sleep(min(60.0, max(hint, 5.0 * 2 ** k)))
                continue
            if r.status_code >= 500:
                if not safe:
                    raise AmbiguousSubmit(r.status_code, "server error")
                if k < tries - 1:
                    self.sleep(min(30, 2 ** k))
                    continue
            if not r.ok:
                try:
                    msg = str(r.json().get("message", ""))[:200]
                except Exception:
                    msg = r.reason or "error"
                raise AlpacaError(r.status_code, msg)
            return r.json() if r.content else None


def _pair(names):
    k, s = os.environ.get(names[0]), os.environ.get(names[1])
    return (k.strip(), s.strip()) if k and s else None


class TradingAPI(_Rest):
    def __init__(self, key: str, secret: str, url: str = PAPER_URL, **kw):
        assert_paper(url, key)
        super().__init__(PAPER_URL, key, secret, **kw)

    @classmethod
    def from_env(cls, strategy: str) -> "TradingAPI":
        names = STRATEGY_PAIRS[strategy]
        p = _pair(names)
        if not p:
            raise AlpacaError(None, f"no trading keys for {strategy}: set {names[0]} and {names[1]}")
        if p[0] == os.environ.get("PATTERN_ALPACA_API_KEY", "").strip():
            raise LiveTradingRefused("these keys belong to the archived pattern trader's account")
        if any(p[0] == (_pair(o) or ("",))[0] for s, o in STRATEGY_PAIRS.items() if s != strategy):
            raise LiveTradingRefused("two strategies have the same key; each needs its own account")
        return cls(*p)

    def account(self): return self.call("GET", "/v2/account")
    def clock(self): return self.call("GET", "/v2/clock")
    def positions(self): return self.call("GET", "/v2/positions")
    def asset(self, s): return self.call("GET", f"/v2/assets/{s}")

    def orders(self, status="open", after=None):
        q = {"status": status, "limit": 500, "nested": "false", "direction": "asc"}
        if after:
            q["after"] = after
        return self.call("GET", "/v2/orders", params=q)

    def order_by_client_id(self, cid):
        try:
            return self.call("GET", "/v2/orders:by_client_order_id", params={"client_order_id": cid})
        except AlpacaError as e:
            if e.status == 404:
                return None
            raise

    def submit(self, body: dict): return self.call("POST", "/v2/orders", json=body)
    def cancel(self, order_id): return self.call("DELETE", f"/v2/orders/{order_id}")


class DataAPI(_Rest):
    def __init__(self, key, secret, source="", **kw):
        super().__init__(DATA_URL, key, secret, **kw)
        self.source = source

    @classmethod
    def from_env(cls, strategy: str | None = None) -> "DataAPI":
        tried, own = [], STRATEGY_PAIRS.get(strategy)
        for names in ([own] if own else []) + [x for x in DATA_PAIRS if x != own]:
            p = _pair(names)
            if not p:
                continue
            api = cls(*p, source=names[0])
            try:
                api.call("GET", "/v2/stocks/SPY/quotes/latest", params={"feed": "iex"}, tries=3)
                return api
            except AlpacaError as e:
                tried.append(f"{names[0]} -> {e.status}")
        raise AlpacaError(None, "no working market-data keys; tried: " + (", ".join(tried) or "none set"))

    def bars(self, symbols, timeframe, start, end, feed="sip", adjustment="raw"):
        """Yield (symbol, bar) pairs, following pagination."""
        q = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start, "end": end,
             "feed": feed, "adjustment": adjustment, "limit": 10000, "sort": "asc"}
        while True:
            r = self.call("GET", "/v2/stocks/bars", params=q)
            for s, bars in (r.get("bars") or {}).items():
                for b in bars:
                    yield s, b
            if not r.get("next_page_token"):
                return
            q["page_token"] = r["next_page_token"]

    def latest_quotes(self, symbols, feed="iex"):
        return self.call("GET", "/v2/stocks/quotes/latest",
                         params={"symbols": ",".join(symbols), "feed": feed})["quotes"]

    def quotes(self, symbol, start, end, feed="sip", limit=200):
        return self.call("GET", f"/v2/stocks/{symbol}/quotes",
                         params={"start": start, "end": end, "feed": feed, "limit": limit}).get("quotes") or []
