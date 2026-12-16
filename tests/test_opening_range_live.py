"""The live session against a fake broker. No network."""
import numpy as np
import pandas as pd
import pytest
import yaml

from qtp.config import ROOT
from qtp.data.calendar import default_calendar
from qtp.execution.alpaca_api import AlpacaError, AmbiguousSubmit
from qtp.execution.executor import Blocked
from qtp.execution.runner import SimClock
from qtp.risk.manager import KillSwitch
from qtp.storage.db import Store
from qtp.strategies.opening_range import live as L

S = default_calendar().session("2026-12-10")
NAMES = ["UP", "DN", "QUIET", "THIN", "HARD"]


class Data:
    """Daily and five-minute bars. Volume triples today except for QUIET."""

    def bars(self, symbols, tf, start, end, feed, adj):
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        for s in symbols:
            for x in default_calendar().between("2026-11-01", "2026-12-10"):
                up = -1 if s in ("DN", "HARD") else 1
                if tf == "1Day" and a <= x.open <= b and x.date < S.date:
                    v = 1e5 if s == "THIN" else 5e6
                    yield s, dict(t=x.open.isoformat(), o=100, h=102, l=98, c=100, v=v)
                if tf == "5Min" and a <= x.open <= b:
                    v = 3000 if x.date == S.date and s != "QUIET" else 900 if x.date == S.date else 1000
                    yield s, dict(t=x.open.isoformat(), o=100, h=100.5, l=99.5, c=100 + .3 * up, v=v)


class Api:
    def __init__(self, fill=("UP",), slow_exit=0, fail=None):
        self.fill, self.slow, self.fail, self.sent, self.pos, self.open = fill, slow_exit, fail, [], {}, {}

    def account(self):
        return dict(status="ACTIVE", account_number="X1", equity="100000")

    def call(self, m, path, params=None):
        if path == "/v2/assets":
            return [dict(symbol=s, exchange="NYSE", tradable=True, shortable=s != "HARD", easy_to_borrow=True) for s in NAMES]
        out = []
        for b in self.sent:
            q = b["qty"] if b["type"] == "market" or b["symbol"] in self.fill else "0"
            out.append({**b, "status": "filled" if q != "0" else "canceled", "filled_qty": q, "filled_avg_price": "100.5"})
        return out

    def submit(self, b):
        if self.fail:
            raise self.fail
        self.sent.append(b)
        q = int(b["qty"]) * (1 if b["side"] == "buy" else -1)
        o = {**b, "id": b["client_order_id"], "filled_qty": "0"}
        if b["type"] == "market":
            if self.slow:
                self.open[o["id"]] = o
            else:
                self.pos[b["symbol"]] = self.pos.get(b["symbol"], 0) + q
        elif b["symbol"] in self.fill:
            self.pos[b["symbol"]] = q
            self.open["leg" + b["symbol"]] = dict(id="leg" + b["symbol"], symbol=b["symbol"], client_order_id="abc", filled_qty="0")
        else:
            self.open[o["id"]] = o
        return o

    def positions(self):
        return [dict(symbol=s, qty=str(q)) for s, q in self.pos.items() if q]

    def orders(self, status="open"):
        if self.slow and any(o.get("type") == "market" for o in self.open.values()):
            self.slow -= 1
            if not self.slow:
                for k in [k for k, o in self.open.items() if o.get("type") == "market"]:
                    self.pos[self.open.pop(k)["symbol"]] = 0
        return list(self.open.values())

    def cancel(self, i): self.open.pop(i)
    def order_by_client_id(self, cid): return None


def make(tmp_path, api, start=None, paper=True):
    clock = SimClock(start or S.open - pd.Timedelta(minutes=20))
    c = yaml.safe_load((ROOT / "config" / "opening_range.yaml").read_text())
    store = Store(tmp_path / "o.sqlite", clock)
    return L.Session(c, Data(), api, store, KillSwitch(tmp_path / "K", tmp_path / "ALL"), clock, paper, log=lambda m: None)


def rules(x): return {r["rule"] for r in x.store.rows("SELECT rule FROM risk_events")}


def test_a_full_session(tmp_path):
    api = Api()
    x = make(tmp_path, api)
    x.run(S)
    e = {b["symbol"]: b for b in api.sent if b["type"] == "stop"}
    assert set(e) == {"UP", "DN"}                       # QUIET: volume, THIN: liquidity, HARD: no borrow
    assert (e["UP"]["side"], e["UP"]["stop_price"], e["UP"]["stop_loss"]["stop_price"]) == ("buy", "100.50", "100.10")
    assert (e["DN"]["side"], e["DN"]["stop_price"], e["DN"]["stop_loss"]["stop_price"]) == ("sell", "99.50", "99.90")
    assert int(e["UP"]["qty"]) * 100.5 <= 5000          # one of twenty slots, no leverage
    assert not api.positions() and not api.orders()
    assert x.clock() < S.close and "not_shortable" in rules(x)
    assert len(x.store.rows("SELECT * FROM fills")) == 2


def test_a_restart_never_sends_entries_again(tmp_path):
    api = Api()
    make(tmp_path, api).run(S)
    n = sum(b["type"] == "stop" for b in api.sent)
    make(tmp_path, api, S.open + pd.Timedelta(minutes=6)).run(S)
    assert sum(b["type"] == "stop" for b in api.sent) == n


def test_a_slow_exit_is_not_sent_twice(tmp_path):
    api = Api(slow_exit=4)
    make(tmp_path, api).run(S)
    assert sum(b["type"] == "market" for b in api.sent) == 1 and not api.positions()


def test_late_start_means_no_entries(tmp_path):
    api = Api()
    x = make(tmp_path, api, S.open + pd.Timedelta(minutes=30))
    x.run(S)
    assert not api.sent and "late" in rules(x)


def test_kill_switch_blocks_entries(tmp_path):
    api = Api()
    x = make(tmp_path, api)
    (tmp_path / "ALL").write_text("stop")
    x.run(S)
    assert not api.sent


def test_kill_switch_during_the_day_keeps_stop_losses(tmp_path):
    api = Api()
    x = make(tmp_path, api)
    api.submit(dict(symbol="UP", qty="5", side="buy", type="stop", client_order_id=L.PREFIX + "1"))
    api.submit(dict(symbol="DN", qty="5", side="sell", type="stop", client_order_id=L.PREFIX + "2"))
    x.cancel_entries()
    assert [o["id"] for o in api.orders()] == ["legUP"]


def test_foreign_positions_block_the_account(tmp_path):
    api = Api()
    api.pos["TSLA"] = 3
    with pytest.raises(Blocked):
        make(tmp_path, api).run(S)
    assert not api.sent


@pytest.mark.parametrize("err,rule", [(AlpacaError(422, "no"), "rejected"), (AmbiguousSubmit(None, "x"), "unknown_order")])
def test_failed_orders_are_reported_and_not_resent(tmp_path, err, rule):
    x = make(tmp_path, Api(fail=err))
    x.run(S)
    assert rule in rules(x)


def test_dry_run_sends_nothing(tmp_path):
    api = Api()
    x = make(tmp_path, api, paper=False)
    x.run(S)
    assert not api.sent and len(x.store.rows("SELECT * FROM orders WHERE status='dry-run'")) == 2
