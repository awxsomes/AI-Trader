"""Transaction costs, in one place so that nothing is counted twice.

Backtest fills happen at a bar's opening trade price, treated as the mid. Half
the quoted spread plus slippage is then paid on every trade, and regulatory fees
on sales. Dividends and splits are inside the total-return-adjusted prices, so
they are never booked again as cash (short positions pay dividends this way).
"""
from __future__ import annotations

import json

from qtp.config import var_dir


class CostModel:
    def __init__(self, cfg: dict, etfs, mult: float = 1.0, measured: dict | None = None):
        c = cfg["costs"]
        self.c, self.etfs, self.mult = c, set(etfs), mult
        self.measured = measured or {}
        if measured is None and c["use_measured_spreads"]:
            f = var_dir(cfg, "data") / "spreads.json"
            if f.exists():
                self.measured = {k: v["half_spread_bps"] for k, v in json.loads(f.read_text())["symbols"].items()}

    def _get(self, table: str, s: str) -> float:
        t = self.c[table]
        return t.get(s, t["default_etf" if s in self.etfs else "default_stock"])

    def half_spread(self, s: str) -> float:
        """The larger of the configured and the recently measured figure."""
        return max(self._get("half_spread_bps", s), self.measured.get(s, 0.0))

    def one_way_bps(self, s: str, sell: bool) -> float:
        return self.mult * (self.half_spread(s) + self._get("slippage_bps", s) + self.c["commission_bps"]
                            + (self.c["sell_fee_bps"] if sell else 0.0))

    def cost(self, s: str, qty: float, price: float) -> float:
        return abs(qty) * price * self.one_way_bps(s, qty < 0) * 1e-4

    def round_trip(self, s: str) -> float:
        return (self.one_way_bps(s, True) + self.one_way_bps(s, False)) * 1e-4

    def borrow_per_day(self, short_value: float) -> float:
        return self.mult * abs(short_value) * self.c["borrow_annual"] / 252
