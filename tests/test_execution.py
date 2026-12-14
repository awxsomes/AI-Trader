"""Order handling against fake brokers and fake HTTP. Nothing here can trade."""
import json

import numpy as np
import pandas as pd
import pytest
import requests

from qtp.backtesting.costs import CostModel
from qtp.execution import alpaca_api as api
from qtp.execution.broker import PREFIX, AlpacaPaperBroker, OrderState, Quote, SimBroker
from qtp.execution.executor import Blocked, Executor
from qtp.portfolio.ledger import Book, net_orders, split_shares
from qtp.risk.manager import AssetInfo, KillSwitch, RiskManager
from qtp.storage.db import Store
from qtp.strategies.base import Decision, Signal

DM, IM, SA = "deep_momentum", "intraday_momentum", "statistical_arbitrage"
NOW = pd.Timestamp("2024-04-02 15:00", tz="UTC")
PX = {"SPY": 100.0, "TLT": 50.0, "AAPL": 200.0}


class FakeBroker:
    mode = "paper"

    def __init__(self):
        self.pos, self.log, self.ords, self.alien = {}, [], {}, []
        self.behave = {}                     # symbol -> "reject" | "partial" | "unknown"
        self.assets, self.bp, self.acct = {}, 1e9, "FAKE1"

    def account(self):
        return {"equity": 90_000.0, "buying_power": self.bp, "status": "ACTIVE", "id": self.acct,
                "trading_blocked": False}

    def positions(self): return {k: v for k, v in self.pos.items() if v}
    def open_orders(self): return self.alien + [{"client_order_id": c} for c, o in self.ords.items() if not o.done]
    def asset(self, s): return self.assets.get(s, {"tradable": True, "shortable": True, "easy_to_borrow": True})

    def submit(self, cid, symbol, qty):
        assert cid not in self.ords, "duplicate submission"
        have = self.pos.get(symbol, 0.0)
        assert have * (have + qty) >= 0, "order crosses zero"
        self.log.append((symbol, qty))
        b = self.behave.get(symbol)
        if b == "reject":
            st = OrderState(cid, "rejected", 0.0, None, None, "no")
        elif b == "unknown":
            return OrderState(cid, "unknown", 0.0, None)
        elif b == "partial":
            f = float(np.trunc(qty / 2))
            self.pos[symbol] = have + f
            st = OrderState(cid, "partially_filled", f, PX[symbol])
        else:
            self.pos[symbol] = have + qty
            st = OrderState(cid, "filled", qty, PX[symbol])
        self.ords[cid] = st
        return st

    def order(self, cid): return self.ords.get(cid)

    def cancel(self, cid):
        if not self.ords[cid].done:
            self.ords[cid].status = "canceled"


def quotes(syms):
    return {s: Quote(PX[s] * 0.9999, PX[s] * 1.0001, NOW, "test") for s in syms}


def make(cfg, tmp_path, broker=None, start=(DM, IM, SA), q=quotes, name="t"):
    b = broker or FakeBroker()
    ks = KillSwitch(tmp_path / "KILL")
    ex = Executor(cfg, b, Store(tmp_path / f"{name}.sqlite"), RiskManager(cfg, ks), CostModel(cfg, {"SPY", "TLT"}), q,
                  clock=lambda: NOW, sleep=lambda s: None, fill_timeout=3, alert=lambda m: None)
    ex.start(list(start))
    return ex, b


def dec(sid, atomic=False, ttl=5, **qty):
    return Decision([Signal(sid, s, NOW, NOW, "t", "v", NOW + pd.Timedelta(minutes=ttl), target_qty=float(q))
                     for s, q in qty.items()], atomic=atomic)


# --- ledger and netting ------------------------------------------------------
def test_book_accounting_long_short_flip_and_costs():
    b = Book("x", 1000.0)
    b.apply_fill("A", 10, 10.0, 1.0)
    assert b.apply_fill("A", -15, 12.0) == pytest.approx(20)              # closes 10, opens short 5
    assert b.positions == {"A": -5} and b.avg_cost["A"] == 12.0
    assert b.apply_fill("A", 5, 11.0) == pytest.approx(5)
    assert b.positions == {} and b.cash == pytest.approx(1000 + 25 - 1) and b.realized == 25


def test_netting_and_whole_share_allocation():
    o, = net_orders({"a": {"X": 10.0}, "b": {"X": -4.0}, "c": {"X": 5.0}})
    assert o.broker_qty == 11 and sum(o.crossed.values()) == 0 and o.crossed["b"] == -4
    rest = {k: o.demand[k] - o.crossed[k] for k in o.demand if o.demand[k] != o.crossed[k]}
    for f in range(12):
        s = split_shares(f, rest)
        assert sum(s.values()) == f and all(v == int(v) and v <= rest[k] for k, v in s.items())
    with pytest.raises(ValueError):
        split_shares(12, rest)


# --- executor ----------------------------------------------------------------
def test_equal_virtual_allocation_and_separate_books(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    assert [round(x.cash) for x in ex.books.values()] == [30_000] * 3
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=50), IM: dec(IM, SPY=-20)})
    assert b.log == [("SPY", 30)]                                         # only the net reaches the broker
    assert ex.books[DM].positions == {"SPY": 50} and ex.books[IM].positions == {"SPY": -20}
    kinds = {r["kind"] for r in ex.store.rows("SELECT kind FROM fills")}
    assert kinds == {"broker", "internal_cross"}


def test_duplicate_decision_is_not_resent(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    assert ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=40)})["status"] == "duplicate"
    ex2, _ = make(cfg, tmp_path, b)                                       # and not after a restart either
    assert ex2.execute("k1", "2024-04-02", {DM: dec(DM, SPY=40)})["status"] == "duplicate"
    assert b.log == [("SPY", 10)]


def test_partial_fill_then_cancel_is_booked_once(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    b.behave["SPY"] = "partial"
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=21), IM: dec(IM, SPY=10)})
    assert sum(x.positions.get("SPY", 0) for x in ex.books.values()) == 15 == b.pos["SPY"]
    assert ex.store.rows("SELECT status, filled FROM orders")[0] == {"status": "canceled", "filled": 15.0}


def test_sign_flip_closes_before_reopening(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=30)})
    ex.execute("k2", "2024-04-02", {DM: dec(DM, SPY=-30)})
    assert b.log == [("SPY", 30), ("SPY", -30), ("SPY", -30)]


def test_netted_order_never_crosses_zero_at_the_broker(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    ex.execute("k2", "2024-04-02", {IM: dec(IM, SPY=-40)})                # broker +10 -> -30
    assert b.pos["SPY"] == -30 and ex.books[DM].positions == {"SPY": 10} and ex.books[IM].positions == {"SPY": -40}


def test_rejection_keeps_ledger_and_repeated_failures_trip_kill_switch(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    b.behave["SPY"] = "reject"
    for k in range(5):
        ex.execute(f"k{k}", "2024-04-02", {DM: dec(DM, SPY=10)})
    assert ex.books[DM].positions == {} and ex.risk.kill.active
    b.behave.clear()
    n = len(b.log)
    ex.execute("k9", "2024-04-02", {DM: dec(DM, SPY=10)})
    assert len(b.log) == n


def test_unknown_submission_blocks_until_resolved(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    b.behave["SPY"] = "unknown"
    with pytest.raises(Blocked):
        ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    with pytest.raises(Blocked):
        ex.execute("k2", "2024-04-02", {DM: dec(DM, TLT=10)})
    with pytest.raises(Blocked):                                          # still unknown after a restart
        make(cfg, tmp_path, b)
    cid = ex.store.rows("SELECT cid FROM orders")[0]["cid"]
    b.ords[cid], b.pos["SPY"] = OrderState(cid, "filled", 10.0, 100.0), 10.0
    ex2, _ = make(cfg, tmp_path, b)                                       # it had filled: recovered and booked
    assert ex2.books[DM].positions == {"SPY": 10}


def test_restart_recovers_books_and_unsent_orders(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10), SA: dec(SA, AAPL=-5)})
    ex.store.add_order(cid=PREFIX + "x", session="2024-04-02", symbol="TLT", qty=5, status="new", demand='{"deep_momentum": 5}')
    ex2, _ = make(cfg, tmp_path, b)
    assert ex2.books[DM].positions == {"SPY": 10} and ex2.books[SA].positions == {"AAPL": -5}
    assert ex2.store.rows("SELECT status FROM orders WHERE cid=?", PREFIX + "x")[0]["status"] == "never_sent"
    assert ("TLT", 5) not in b.log


def test_unknown_positions_orders_or_account_block(cfg, tmp_path):
    b = FakeBroker()
    b.pos["TSLA"] = 7
    with pytest.raises(Blocked, match="TSLA"):
        make(cfg, tmp_path, b)
    assert b.log == [] and b.pos == {"TSLA": 7}                           # reported, never touched
    b = FakeBroker()
    b.alien = [{"client_order_id": "manual-1"}]
    with pytest.raises(Blocked, match="elsewhere"):
        make(cfg, tmp_path, b, name="u")
    ex, b = make(cfg, tmp_path, name="v")
    b.acct = "OTHER"
    with pytest.raises(Blocked, match="different account"):
        make(cfg, tmp_path, b, name="v")


def test_mismatch_appearing_mid_run_blocks(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    b.pos["SPY"] = 4
    with pytest.raises(Blocked, match="SPY"):
        ex.execute("k2", "2024-04-02", {DM: dec(DM, SPY=20)})


def test_missing_quote_blocks_entries_but_not_exits(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {IM: dec(IM, SPY=10)})
    ex.quotes = lambda syms: {}
    ex.execute("k2", "2024-04-02", {IM: dec(IM, SPY=20)})
    assert ex.books[IM].positions == {"SPY": 10}
    ex.execute("k3", "2024-04-02", {IM: Decision([])})
    assert ex.books[IM].positions == {} and b.positions() == {}


def test_expired_signal_is_not_traded(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    d = dec(IM, SPY=10)
    ex.clock = lambda: NOW + pd.Timedelta(minutes=6)
    ex.execute("k1", "2024-04-02", {IM: d})
    assert b.log == []


def test_hedge_is_all_or_nothing(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    b.assets["AAPL"] = {"tradable": True, "shortable": False}
    ex.execute("k1", "2024-04-02", {SA: dec(SA, atomic=True, AAPL=-5, SPY=8)})
    assert b.log == []
    rules = [r["rule"] for r in ex.store.rows("SELECT rule FROM risk_events")]
    assert "not_shortable" in rules and "hedge_incomplete" in rules


def test_buying_power(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    b.bp = 500.0
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    assert b.log == []


def test_stop_cancels_only_platform_orders(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    mine = PREFIX + "mine"
    ex.store.add_order(cid=mine, session="s", symbol="SPY", qty=1, status="sent", demand="{}")
    b.ords[mine] = OrderState(mine, "new", 0.0, None)
    b.ords["manual"] = OrderState("manual", "new", 0.0, None)
    b.ords[PREFIX + "foreign"] = OrderState(PREFIX + "foreign", "new", 0.0, None)
    assert ex.cancel_platform_orders() == 1
    assert b.ords[mine].status == "canceled" and b.ords["manual"].status == "new"


def test_kill_switch_survives_restart_and_allows_reduction(cfg, tmp_path):
    ex, b = make(cfg, tmp_path)
    ex.execute("k1", "2024-04-02", {DM: dec(DM, SPY=10)})
    ex.risk.kill.trip("test")
    ex2, _ = make(cfg, tmp_path, b)
    assert ex2.risk.kill.active
    ex2.execute("k2", "2024-04-02", {DM: dec(DM, SPY=20, TLT=5)})
    assert ex2.books[DM].positions == {"SPY": 10}
    ex2.execute("k3", "2024-04-02", {DM: dec(DM, SPY=-20)})
    assert ex2.books[DM].positions == {}


# --- risk gate ---------------------------------------------------------------
@pytest.mark.parametrize("info,rule", [
    (AssetInfo(tradable=False), "untradable"), (AssetInfo(quote_age=99), "stale_quote"),
    (AssetInfo(spread_bps=80), "wide_spread"), (AssetInfo(adv=1000), "illiquid")])
def test_gate_refuses_new_risk(cfg, info, rule):
    r = RiskManager(cfg).gate(DM, 1e5, {}, {"SPY": 100.0}, PX, {"SPY": info})
    assert r.targets == {} and [e.rule for e in r.events] == [rule]


def test_position_gross_and_net_limits(cfg):
    rm = RiskManager(cfg)
    r = rm.gate(DM, 1e5, {}, {"SPY": 900.0}, PX)
    assert r.targets["SPY"] == pytest.approx(250)                         # 25% of equity
    r = rm.gate(IM, 1e5, {}, {"SPY": 900.0, "TLT": 1500.0}, PX)
    assert sum(abs(q) * PX[s] for s, q in r.targets.items()) == pytest.approx(1e5)
    k, ev = rm.portfolio_scale(1e5, {"a": {"SPY": 800.0}, "b": {"SPY": -700.0}}, PX)
    assert k == pytest.approx(1 / 1.5) and ev


def test_daily_loss_halt_and_drawdown_kill(cfg, tmp_path):
    ks = KillSwitch(tmp_path / "K")
    rm = RiskManager(cfg, ks)
    rm.on_session(pd.Timestamp("2024-04-02"), {DM: 100.0})
    assert [e.rule for e in rm.on_equity(DM, 96.0)] == ["daily_loss"]
    g = rm.gate(DM, 96.0, {"TLT": 1.0}, {"TLT": 2.0, "SPY": 1.0}, PX)
    assert g.targets == {"TLT": 1.0}
    rm2 = RiskManager(cfg, ks)
    rm2.restore(json.loads(json.dumps(rm.snapshot())))
    assert DM in rm2.halted
    rm2.on_session(pd.Timestamp("2024-04-03"), {DM: 96.0})
    assert DM not in rm2.halted
    rm2.on_equity(DM, 79.0)
    assert ks.active


# --- Alpaca client -----------------------------------------------------------
class Http:
    def __init__(self, *replies): self.replies, self.calls = list(replies), []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw.get("json")))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        code, body, *h = r
        x = requests.Response()
        x.status_code, x._content = code, json.dumps(body).encode()
        x.headers.update(h[0] if h else {})
        return x


def client(*replies):
    h, naps = Http(*replies), []
    t = api.TradingAPI("PKTEST", "s", session=h, sleep=naps.append)
    t.throttle.gap = 0
    return t, h, naps


ORDER = {"id": "1", "client_order_id": PREFIX + "a", "status": "filled", "side": "buy", "filled_qty": "3", "filled_avg_price": "10"}


def test_live_endpoints_and_keys_are_refused(monkeypatch):
    with pytest.raises(api.LiveTradingRefused):
        api.TradingAPI("PKX", "s", url="https://api.alpaca.markets")
    with pytest.raises(api.LiveTradingRefused):
        api.TradingAPI("AKLIVE", "s")
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")
    with pytest.raises(api.LiveTradingRefused):
        api.TradingAPI("PKX", "s")


def test_other_programs_keys_are_refused_for_trading(monkeypatch):
    monkeypatch.setenv("PATTERN_ALPACA_API_KEY", "PKA")
    monkeypatch.setenv("PATTERN_ALPACA_SECRET_KEY", "s")
    with pytest.raises(api.AlpacaError, match="no trading keys"):
        api.TradingAPI.from_env("intraday_momentum")
    monkeypatch.setenv("QTP_IM_ALPACA_API_KEY", "PKA")
    monkeypatch.setenv("QTP_IM_ALPACA_SECRET_KEY", "s")
    with pytest.raises(api.LiveTradingRefused, match="pattern"):
        api.TradingAPI.from_env("intraday_momentum")


def test_each_strategy_uses_only_its_own_keys(monkeypatch):
    for a in ("QTP", "QTP_IM"):
        monkeypatch.setenv(f"{a}_ALPACA_API_KEY", "PK" + a)
        monkeypatch.setenv(f"{a}_ALPACA_SECRET_KEY", "s")
    assert api.TradingAPI.from_env("intraday_momentum")._h["APCA-API-KEY-ID"] == "PKQTP_IM"
    with pytest.raises(api.AlpacaError, match="QTP_DM_ALPACA_API_KEY"):     # no fallback to another account
        api.TradingAPI.from_env("deep_momentum")
    monkeypatch.setenv("QTP_DM_ALPACA_API_KEY", "PKQTP_IM")
    monkeypatch.setenv("QTP_DM_ALPACA_SECRET_KEY", "s")
    for s in ("deep_momentum", "intraday_momentum"):
        with pytest.raises(api.LiveTradingRefused, match="same key"):
            api.TradingAPI.from_env(s)


def test_secrets_do_not_appear_in_repr_or_errors():
    t, _, _ = client((401, {"message": "unauthorized."}))
    with pytest.raises(api.AlpacaError) as e:
        t.account()
    assert "PKTEST" not in repr(t) + str(e.value)


def test_reads_retry_on_network_errors_and_rate_limits():
    t, h, naps = client(requests.ConnectionError(), (429, {}, {"Retry-After": "25"}), (503, {}), (200, {"ok": 1}))
    assert t.account() == {"ok": 1} and len(h.calls) == 4 and 25 in naps
    t, _, naps = client(*[(429, {}, {"Retry-After": "1"})] * 3, (200, {"ok": 1}))
    assert t.account() == {"ok": 1} and naps == [5, 10, 20]         # a short hint does not defeat the back-off


def test_rate_limited_order_is_retried_but_timeout_is_looked_up():
    t, h, _ = client((429, {}), (200, ORDER))
    assert AlpacaPaperBroker(t).submit(PREFIX + "a", "SPY", 3).filled == 3
    t, h, _ = client(requests.Timeout(), (404, {"message": "x"}), (200, ORDER))
    st = AlpacaPaperBroker(t, sleep=lambda s: None).submit(PREFIX + "a", "SPY", 3)
    assert st.status == "filled" and [c[0] for c in h.calls].count("POST") == 1


def test_lost_order_is_reported_unknown_not_resent():
    t, h, _ = client(requests.Timeout(), *[(404, {"message": "x"})] * 4)
    st = AlpacaPaperBroker(t, sleep=lambda s: None).submit(PREFIX + "a", "SPY", 3)
    assert st.status == "unknown" and [c[0] for c in h.calls].count("POST") == 1


def test_broker_refuses_fractions_and_untagged_orders():
    t, h, _ = client()
    with pytest.raises(ValueError):
        AlpacaPaperBroker(t).submit(PREFIX + "a", "SPY", 1.5)
    with pytest.raises(ValueError):
        AlpacaPaperBroker(t).submit("abc", "SPY", 1)
    assert h.calls == []


# --- modes -------------------------------------------------------------------
def test_dry_run_broker_has_no_network_handle(cfg, tmp_path):
    b = SimBroker(Store(tmp_path / "d.sqlite"), quotes)
    assert not any(isinstance(v, (api._Rest, requests.Session)) for v in vars(b).values())
    assert b.submit(PREFIX + "1", "SPY", 5).avg_price == pytest.approx(100.01)
    assert b.submit(PREFIX + "1", "SPY", 5).filled == 5 and b.positions() == {"SPY": 5}      # idempotent


def test_paper_mode_needs_enabled_flag_and_confirmation(cfg):
    from qtp import cli
    assert cfg[DM]["enabled"] is cfg[IM]["enabled"] is cfg[SA]["enabled"] is False
    args = lambda **k: type("A", (), dict(mode="paper", strategies="im", confirm="", replay=None, replay_end=None,
                                          sessions=1) | k)()
    with pytest.raises(SystemExit, match="not enabled"):
        cli.cmd_run(cfg, args(confirm=cli.CONFIRM))
    cfg[IM]["enabled"] = True
    with pytest.raises(SystemExit, match="confirm"):
        cli.cmd_run(cfg, args())


def test_failed_exit_is_retried_until_flat(cfg, tmp_path):
    from conftest import minute_panels
    from qtp.data.calendar import default_calendar
    from qtp.data.panel import MarketView
    from qtp.execution.runner import Runner, SimClock
    from qtp.strategies.intraday_momentum.strategy import IntradayMomentum
    cfg[IM].update(lookback=30, rule="always_long")
    p, _ = minute_panels()
    s = default_calendar().session("2024-04-02")
    clock = SimClock(s.open)

    class Feed:
        feed = "test"
        def prepare(self, s): pass
        def view(self, sid, now, delay): return MarketView(p, now - delay)
        def quotes(self, syms): return {x: Quote(99.99, 100.01, clock(), "t") for x in syms}

    class Flaky(FakeBroker):
        def submit(self, cid, symbol, qty):
            self.behave = {"SPY": "reject"} if qty < 0 and sum(q < 0 for _, q in self.log) < 2 else {}
            return super().submit(cid, symbol, qty)

    ks = KillSwitch(tmp_path / "K")
    b, f = Flaky(), Feed()
    ex = Executor(cfg, b, Store(tmp_path / "r.sqlite", clock), RiskManager(cfg, ks), CostModel(cfg, {"SPY"}), f.quotes,
                  clock=clock, sleep=clock.sleep, alert=lambda m: None)
    ex.start([IM])
    Runner({IM: IntradayMomentum(cfg)}, f, ex, clock, log=lambda m: None).run_session(s)
    assert b.log[0][1] > 0 and b.positions() == {} and len(b.log) == 4
    assert [r["rule"] for r in ex.store.rows("SELECT rule FROM risk_events")].count("liquidation_retry") == 2
