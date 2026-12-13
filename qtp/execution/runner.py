"""Session loop for dry-run and paper modes."""
from __future__ import annotations

import time

import pandas as pd

from qtp.data.calendar import Session, default_calendar
from qtp.data.quality import DataQualityError
from qtp.execution.alpaca_api import AlpacaError
from qtp.execution.executor import Blocked, Executor
from qtp.risk.manager import RiskEvent
from qtp.strategies.base import BookState, Decision, Strategy
from qtp.strategies.deep_momentum.train import CheckpointError

GRACE = pd.Timedelta(minutes=4)         # later than this, an entry decision is dropped


class SimClock:
    """Simulated time for replays: sleeping moves the clock."""

    def __init__(self, start: pd.Timestamp):
        self.t = start

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += pd.Timedelta(seconds=seconds)


class RealClock:
    def __call__(self):
        return pd.Timestamp.now(tz="UTC")

    def sleep(self, seconds):
        time.sleep(seconds)


class Runner:
    def __init__(self, strategies: dict[str, Strategy], feed, ex: Executor, clock, log=print):
        self.st, self.feed, self.ex, self.clock, self.log = strategies, feed, ex, clock, log
        for sid, s in strategies.items():
            s.set_state(ex.store.get(f"state_{sid}", {}))

    def say(self, msg, level="INFO"):
        self.ex.store.log(msg, level)
        self.log(f"[{self.clock().tz_convert('America/New_York'):%Y-%m-%d %H:%M:%S} ET] {msg}")

    def events(self, s: Session) -> list[tuple[pd.Timestamp, list[str]]]:
        """Simultaneous decisions are grouped, so that they net against each other."""
        by: dict[pd.Timestamp, list[str]] = {}
        for sid, st in self.st.items():
            for t in st.schedule(s):
                by.setdefault(t + st.live_delay, []).append(sid)
        return sorted(by.items())

    def run_session(self, s: Session):
        self.say(f"session {s.date.date()}: {', '.join(self.st)} ({self.ex.broker.mode}, quotes {self.feed.feed})")
        try:
            self.feed.prepare(s)
        except (DataQualityError, AlpacaError) as e:
            # positions still have to be managed, so continue; decisions refresh data again
            self._risk(s, "portfolio", "data", str(e))
        for t, sids in self.events(s):
            while self.clock() < t:
                self.clock.sleep(min(30.0, (t - self.clock()).total_seconds()))
            self.step(s, t, sids)
        for sid, st in self.st.items():
            if st.must_be_flat(s) is not None:
                self.ensure_flat(s, sid)
        self.say("session finished")

    def step(self, s: Session, t: pd.Timestamp, sids: list[str]):
        decisions: dict[str, Decision] = {}
        for sid in sids:
            st, now = self.st[sid], self.clock()
            flat = st.must_be_flat(s)
            leaving = flat is not None and t >= flat
            if now > t + GRACE and not leaving:
                self._risk(s, sid, "late_decision", f"{(now - t).total_seconds():.0f}s late; skipped")
                continue
            if leaving:
                decisions[sid] = Decision([])           # exits need no data
                continue
            planned = t - st.live_delay
            try:
                view = self.feed.view(sid, planned, st.data_delay)
                b = self.ex.books[sid]
                px = {**self.ex.store.get("last_px", {}), **{k: q.mid for k, q in self.feed.quotes(
                    sorted(b.positions)).items() if q.ok}} if b.positions else {}
                eq = b.equity({**b.avg_cost, **px})
                d = st.decide(view, planned, s, BookState(eq, dict(b.positions)))
            except (DataQualityError, CheckpointError, AlpacaError) as e:
                self._risk(s, sid, "blocked", f"{type(e).__name__}: {e}")
                continue
            if d is not None:
                decisions[sid] = d
                if d.diagnostics:
                    self.say(f"{sid}: " + ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                                    for k, v in d.diagnostics.items()))
            self.ex.store.put(f"state_{sid}", st.get_state())
        if decisions:
            r = self.ex.execute(f"{s.date.date()}|{t.isoformat()}|{'+'.join(sorted(decisions))}", s.date.date(), decisions)
            if r.get("orders"):
                self.say(f"{r['orders']} broker orders for {', '.join(decisions)}")

    def ensure_flat(self, s: Session, sid: str):
        """Retry a failed intraday liquidation until the close, then alert."""
        k = 0
        while self.ex.books[sid].positions and self.clock() < s.close:
            k += 1
            self._risk(s, sid, "liquidation_retry", f"attempt {k}: {self.ex.books[sid].positions}")
            self.ex.execute(f"{s.date.date()}|flat-retry-{k}|{sid}", s.date.date(), {sid: Decision([])})
            self.clock.sleep(5)
        if self.ex.books[sid].positions:
            self._risk(s, sid, "NOT_FLAT", f"still holding {self.ex.books[sid].positions} after the close; act by hand")

    def _risk(self, s, sid, rule, detail):
        self.ex.store.add_risk(s.date.date(), RiskEvent(sid, rule, detail))
        self.say(f"ALERT {sid} {rule}: {detail}", "ERROR")

    def run_forever(self, sessions: int | None = None):
        n = 0
        while sessions is None or n < sessions:
            s = default_calendar().next_after(self.clock())
            wake = s.open - pd.Timedelta(minutes=20)
            if self.clock() < wake:
                self.say(f"waiting for {s.date.date()}")
            while self.clock() < wake:
                self.clock.sleep(min(60.0, (wake - self.clock()).total_seconds()))
            try:
                self.run_session(s)
            except Blocked as e:
                self.say(f"BLOCKED: {e}", "ERROR")
                raise
            while self.clock() < s.close:
                self.clock.sleep(min(60.0, (s.close - self.clock()).total_seconds()))
            n += 1
