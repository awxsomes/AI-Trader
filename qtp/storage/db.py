"""SQLite persistence for dry-run and paper state. One file per mode."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals(id INTEGER PRIMARY KEY, at TEXT, session TEXT, strategy TEXT, symbol TEXT,
  event_time TEXT, decision_time TEXT, expiry TEXT, target_weight REAL, target_qty REAL, confidence REAL,
  reason TEXT, model_version TEXT);
CREATE TABLE IF NOT EXISTS orders(cid TEXT PRIMARY KEY, at TEXT, session TEXT, symbol TEXT, qty REAL,
  demand TEXT, status TEXT, broker_id TEXT, filled REAL DEFAULT 0, avg_price REAL, ref_price REAL,
  booked_qty REAL DEFAULT 0, booked_value REAL DEFAULT 0, message TEXT);
CREATE TABLE IF NOT EXISTS fills(id INTEGER PRIMARY KEY, at TEXT, session TEXT, strategy TEXT, symbol TEXT,
  qty REAL, price REAL, kind TEXT, cid TEXT, est_cost REAL);
CREATE TABLE IF NOT EXISTS books(strategy TEXT PRIMARY KEY, body TEXT);
CREATE TABLE IF NOT EXISTS risk_events(id INTEGER PRIMARY KEY, at TEXT, session TEXT, strategy TEXT, rule TEXT,
  symbol TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS equity(at TEXT, session TEXT, strategy TEXT, equity REAL, cash REAL, gross REAL,
  net REAL, realized REAL, unrealized REAL, est_costs REAL, PRIMARY KEY(at, strategy));
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS decisions(key TEXT PRIMARY KEY, at TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, at TEXT, level TEXT, message TEXT);
"""
EXPORTED = ("signals", "orders", "fills", "risk_events", "equity", "log")


class Store:
    def __init__(self, path: str | Path, clock=None):
        self.con = sqlite3.connect(str(path))
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.executescript(SCHEMA)
        self.clock = clock or (lambda: pd.Timestamp.now(tz="UTC"))

    def close(self):
        self.con.close()

    def _put(self, table, kw, verb="INSERT"):
        self.con.execute(f"{verb} INTO {table}({','.join(kw)}) VALUES({','.join('?' * len(kw))})", list(kw.values()))

    def rows(self, sql, *a) -> list[dict]:
        cur = self.con.execute(sql, a)
        names = [c[0] for c in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def now(self) -> str:
        return self.clock().isoformat()

    def get(self, k, default=None):
        r = self.rows("SELECT v FROM kv WHERE k=?", k)
        return json.loads(r[0]["v"]) if r else default

    def put(self, k, v):
        with self.con:
            self._put("kv", {"k": k, "v": json.dumps(v, default=str)}, "INSERT OR REPLACE")

    def log(self, message, level="INFO"):
        with self.con:
            self._put("log", dict(at=self.now(), level=level, message=message))

    def add_signal(self, session, s):
        with self.con:
            self._put("signals", dict(
                at=self.now(), session=str(session), strategy=s.strategy, symbol=s.symbol,
                event_time=str(s.event_time), decision_time=str(s.decision_time), expiry=str(s.expiry),
                target_weight=s.target_weight, target_qty=s.target_qty, confidence=s.confidence,
                reason=s.reason, model_version=s.model_version))

    def add_risk(self, session, e):
        with self.con:
            self._put("risk_events", dict(at=self.now(), session=str(session), strategy=e.strategy, rule=e.rule,
                                          symbol=e.symbol, detail=e.detail))

    def add_order(self, **kw) -> bool:
        """False if this client order ID already exists (a duplicate attempt)."""
        try:
            with self.con:
                self._put("orders", {"at": self.now(), **kw})
            return True
        except sqlite3.IntegrityError:
            return False

    def set_order(self, cid, **kw):
        with self.con:
            self.con.execute(f"UPDATE orders SET {','.join(k + '=?' for k in kw)} WHERE cid=?", [*kw.values(), cid])

    def begin_decision(self, key) -> bool:
        """False if this decision was already started, e.g. before a restart."""
        try:
            with self.con:
                self._put("decisions", dict(key=key, at=self.now(), status="started"))
            return True
        except sqlite3.IntegrityError:
            return False

    def end_decision(self, key, status="done"):
        with self.con:
            self.con.execute("UPDATE decisions SET status=? WHERE key=?", (status, key))

    def book_fills(self, books: list, fills: list[dict], cid: str | None = None, order: dict | None = None):
        """Fills, books and the order row change in one transaction, so a crash
        cannot leave a fill recorded but not booked, or booked twice."""
        with self.con:
            for f in fills:
                self._put("fills", {"at": self.now(), **f})
            for b in books:
                self._put("books", {"strategy": b.strategy, "body": json.dumps(b.__dict__)}, "INSERT OR REPLACE")
            if cid and order:
                self.con.execute(f"UPDATE orders SET {','.join(k + '=?' for k in order)} WHERE cid=?",
                                 [*order.values(), cid])

    def load_books(self) -> dict:
        from qtp.portfolio.ledger import Book
        return {r["strategy"]: Book(**json.loads(r["body"])) for r in self.rows("SELECT * FROM books")}

    def add_equity(self, session, strategy, **kw):
        with self.con:
            self._put("equity", {"at": self.now(), "session": str(session), "strategy": strategy, **kw},
                      "INSERT OR REPLACE")

    def export(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        for t in EXPORTED:
            pd.DataFrame(self.rows(f"SELECT * FROM {t}")).to_csv(out / f"{t}.csv", index=False)
