"""Virtual strategy books, cross-strategy netting and fill allocation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Book:
    """Cash and positions of one strategy. Short sales add to cash."""
    strategy: str
    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    avg_cost: dict[str, float] = field(default_factory=dict)
    realized: float = 0.0
    costs: float = 0.0              # explicit costs already taken out of cash
    traded: float = 0.0

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(q * prices[s] for s, q in self.positions.items())

    def unrealized(self, prices) -> float:
        return sum(q * (prices[s] - self.avg_cost[s]) for s, q in self.positions.items())

    def exposure(self, prices) -> tuple[float, float]:
        v = [q * prices[s] for s, q in self.positions.items()]
        return sum(map(abs, v)), sum(v)

    def apply_fill(self, symbol: str, qty: float, price: float, fee: float = 0.0) -> float:
        """Signed qty. Returns realised P&L (before fee) from any closed part."""
        if qty == 0:
            return 0.0
        pos, avg = self.positions.get(symbol, 0.0), self.avg_cost.get(symbol, 0.0)
        self.cash -= qty * price + fee
        self.costs += fee
        self.traded += abs(qty * price)
        pnl = 0.0
        if pos * qty < 0:                                   # reducing
            closed = min(abs(qty), abs(pos)) * (1 if pos > 0 else -1)
            pnl = closed * (price - avg)
        new = pos + qty
        if abs(new) < 1e-9:
            self.positions.pop(symbol, None)
            self.avg_cost.pop(symbol, None)
        else:
            if pos * new <= 0:                              # opened or flipped
                avg = price
            elif abs(new) > abs(pos):                       # increased
                avg = (pos * avg + qty * price) / new
            self.positions[symbol], self.avg_cost[symbol] = new, avg
        self.realized += pnl
        return pnl

    def charge(self, amount: float):
        self.cash -= amount
        self.costs += amount


@dataclass
class NetOrder:
    symbol: str
    broker_qty: float                    # signed, what reaches the broker
    demand: dict[str, float]             # signed, per strategy
    crossed: dict[str, float]            # signed part filled internally


def split_shares(total: float, demand: dict[str, float]) -> dict[str, float]:
    """Divide `total` pro rata over same-signed demands, in whole shares when the
    total is whole (largest remainders first). The parts always sum to `total`."""
    s = sum(demand.values())
    if not demand or not s or not total:
        return {}
    if total * s < 0 or abs(total) > abs(s) + 1e-6:
        raise ValueError("quantity is inconsistent with the demand")
    raw = {k: total * v / s for k, v in demand.items()}
    if abs(total - round(total)) > 1e-9:
        return raw
    sign = 1 if total > 0 else -1
    out = {k: float(math.floor(abs(v) + 1e-9)) for k, v in raw.items()}
    left = round(abs(total) - sum(out.values()))
    for k in sorted(raw, key=lambda k: out[k] - abs(raw[k]))[:left]:
        out[k] += 1
    return {k: sign * v for k, v in out.items() if v}


def net_orders(deltas: dict[str, dict[str, float]]) -> list[NetOrder]:
    """Combine per-strategy share changes into one broker order per symbol.

    Opposing demands cross internally; the smaller side is filled completely and
    the larger side pro rata. Crosses are labelled so that virtual results can
    be told apart from broker executions.
    """
    by: dict[str, dict[str, float]] = {}
    for strat, d in deltas.items():
        for sym, q in d.items():
            if q:
                by.setdefault(sym, {})[strat] = q
    out = []
    for sym, dem in sorted(by.items()):
        buy = {k: q for k, q in dem.items() if q > 0}
        sell = {k: q for k, q in dem.items() if q < 0}
        x = min(sum(buy.values()), -sum(sell.values()))
        crossed = {**split_shares(x, buy), **split_shares(-x, sell)} if x else {}
        out.append(NetOrder(sym, sum(dem.values()), dem, {k: crossed.get(k, 0.0) for k in dem}))
    return out
