"""Central pre-trade gate. Every order in every mode passes through here.

The gate works on the desired book: it may shrink or refuse anything that adds
risk, and lets a position move towards zero.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class AssetInfo:
    tradable: bool = True
    shortable: bool = True
    adv: float | None = None            # average daily dollar volume
    spread_bps: float | None = None     # full quoted spread
    quote_age: float | None = None      # seconds


@dataclass
class RiskEvent:
    strategy: str
    rule: str
    detail: str
    symbol: str = ""


@dataclass
class GateResult:
    targets: dict[str, float]
    events: list[RiskEvent] = field(default_factory=list)


def reduces(cur: float, tgt: float) -> bool:
    return tgt == 0 or (cur * tgt > 0 and abs(tgt) <= abs(cur))


def toward_zero(cur: float, tgt: float) -> float:
    """The part of a requested change that adds no risk."""
    if cur * tgt <= 0:
        return 0.0
    return tgt if abs(tgt) < abs(cur) else cur


class KillSwitch:
    """A file, so that it survives restarts and can be tripped by hand."""

    def __init__(self, path: Path, shared: Path | None = None):
        """shared: a second file that stops every strategy. It is only read here."""
        self.path, self.shared = Path(path), Path(shared) if shared else None

    @property
    def active(self) -> bool:
        return self.path.exists() or bool(self.shared and self.shared.exists())

    def trip(self, reason: str):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps({"at": str(pd.Timestamp.now(tz="UTC")), "reason": reason}))

    def reason(self) -> str:
        return " ".join(p.read_text() for p in (self.path, self.shared) if p and p.exists())

    def reset(self):
        self.path.unlink(missing_ok=True)


class RiskManager:
    def __init__(self, cfg: dict, kill: KillSwitch | None = None):
        self.r, self.kill = cfg["risk"], kill
        self.day_start: dict[str, float] = {}
        self.peak: dict[str, float] = {}
        self.day = None
        self.halted: set[str] = set()
        self.failures = 0

    # --- account state -------------------------------------------------------
    def on_session(self, date, equity: dict[str, float]):
        if date != self.day:
            self.day, self.day_start, self.halted = date, dict(equity), set()
        for k, v in equity.items():
            self.peak[k] = max(self.peak.get(k, v), v)

    def on_equity(self, strategy: str, equity: float) -> list[RiskEvent]:
        ev = []
        self.peak[strategy] = max(self.peak.get(strategy, equity), equity)
        start = self.day_start.setdefault(strategy, equity)
        if strategy not in self.halted and equity < start * (1 - self.r["daily_loss"]):
            self.halted.add(strategy)
            ev.append(RiskEvent(strategy, "daily_loss", f"{equity / start - 1:.2%} today"))
        if equity < self.peak[strategy] * (1 - self.r["drawdown"]):
            ev.append(RiskEvent(strategy, "drawdown", f"{equity / self.peak[strategy] - 1:.2%} from peak"))
            if self.kill is not None and not self.kill.active:
                self.kill.trip(f"{strategy} drawdown limit")
        return ev

    def on_order_result(self, ok: bool):
        self.failures = 0 if ok else self.failures + 1
        if self.failures >= self.r["max_consecutive_order_failures"] and self.kill is not None:
            self.kill.trip("too many consecutive order failures")

    def snapshot(self) -> dict:
        return {"day": str(self.day), "day_start": self.day_start, "peak": self.peak,
                "halted": sorted(self.halted), "failures": self.failures}

    def restore(self, s: dict):
        self.day = pd.Timestamp(s["day"]) if s.get("day") not in (None, "None") else None
        self.day_start, self.peak = s.get("day_start", {}), s.get("peak", {})
        self.halted, self.failures = set(s.get("halted", [])), s.get("failures", 0)

    # --- per strategy gate ---------------------------------------------------
    def gate(self, strategy: str, equity: float, current: dict[str, float], targets: dict[str, float],
             prices: dict[str, float], info: dict[str, AssetInfo] | None = None,
             atomic: bool = False) -> GateResult:
        info, ev = info or {}, []
        tgt = {s: targets.get(s, 0.0) for s in set(current) | set(targets)}
        pack = lambda d: GateResult({s: q for s, q in d.items() if q or current.get(s)}, ev)

        stop = None
        if self.kill is not None and self.kill.active:
            stop = "kill_switch"
        elif strategy in self.halted:
            stop = "daily_loss_halt"
        elif not (equity > 0 and math.isfinite(equity)):
            stop = "no_equity"
        if stop:
            out = {s: toward_zero(current.get(s, 0.0), q) for s, q in tgt.items()}
            if out != tgt:
                ev.append(RiskEvent(strategy, stop, "only risk reduction allowed"))
            return pack(out)

        refused = False
        for s, q in list(tgt.items()):
            cur, px, a = current.get(s, 0.0), prices.get(s), info.get(s, AssetInfo())
            if q == cur:
                continue
            if px is None or not math.isfinite(px) or px <= 0:
                ev.append(RiskEvent(strategy, "no_price", "left unchanged", s))
                tgt[s], refused = cur, True
                continue
            if reduces(cur, q):
                if not a.tradable:
                    ev.append(RiskEvent(strategy, "untradable", "cannot reduce", s))
                    tgt[s] = cur
                continue
            cap = self.r["position"][strategy] * equity / px
            if abs(q) > cap * 1.005:
                ev.append(RiskEvent(strategy, "position_limit", f"{q:.2f} -> {cap:.2f} sh", s))
                q = math.copysign(cap, q)
            why = None
            if not a.tradable:
                why = "untradable"
            elif q < 0 and not a.shortable:
                why = "not_shortable"
            elif a.quote_age is not None and a.quote_age > self.r["max_quote_age_seconds"]:
                why = "stale_quote"
            elif a.spread_bps is not None and a.spread_bps > self.r["max_spread_bps"]:
                why = "wide_spread"
            elif a.adv is not None and abs(q - cur) * px > self.r["max_order_adv"] * a.adv:
                why = "illiquid"
            elif abs(q - cur) * px > self.r["max_order_notional"]:
                why = "order_size"
            if why:
                ev.append(RiskEvent(strategy, why, f"change {q - cur:+.2f} sh refused", s))
                q, refused = toward_zero(cur, q), True
            tgt[s] = q
        if atomic and refused:
            ev.append(RiskEvent(strategy, "hedge_incomplete", "all new risk refused"))
            tgt = {s: toward_zero(current.get(s, 0.0), q) for s, q in tgt.items()}

        val = {s: q * prices[s] for s, q in tgt.items() if prices.get(s)}
        for rule, size, lim in (("gross_limit", lambda: sum(map(abs, val.values())), self.r["strategy_gross"]),
                                ("net_limit", lambda: abs(sum(val.values())), self.r["strategy_net"])):
            x = size()
            if x > lim * equity * 1.005:
                k = lim * equity / x
                ev.append(RiskEvent(strategy, rule, f"scaled by {k:.3f}"))
                tgt = {s: q * k for s, q in tgt.items()}
                val = {s: v * k for s, v in val.items()}
        return pack(tgt)

    def portfolio_scale(self, total_equity: float, targets: dict[str, dict[str, float]],
                        prices: dict[str, float]) -> tuple[float, list[RiskEvent]]:
        """Common scale for all strategies if the combined book is too large.
        Gross is summed over strategies before netting (the conservative way)."""
        v = [q * prices[s] for d in targets.values() for s, q in d.items() if prices.get(s)]
        k, ev = 1.0, []
        for rule, x, lim in (("portfolio_gross", sum(map(abs, v)), self.r["portfolio_gross"]),
                             ("portfolio_net", abs(sum(v)), self.r["portfolio_net"])):
            if x > lim * total_equity * 1.005 and x > 0:
                k = min(k, lim * total_equity / x)
                ev.append(RiskEvent("portfolio", rule, f"scaled by {k:.3f}"))
        return k, ev
