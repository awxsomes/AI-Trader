"""Interface shared by all strategies in backtest, dry-run and paper modes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from qtp.data.calendar import Session
from qtp.data.panel import MarketView


@dataclass(frozen=True)
class Signal:
    strategy: str
    symbol: str
    event_time: pd.Timestamp        # newest market data used
    decision_time: pd.Timestamp
    reason: str
    model_version: str
    expiry: pd.Timestamp            # not executable after this
    target_weight: float | None = None   # fraction of the strategy's equity
    target_qty: float | None = None
    confidence: float | None = None

    def __post_init__(self):
        if (self.target_weight is None) == (self.target_qty is None):
            raise ValueError("give exactly one of target_weight and target_qty")
        if self.event_time > self.decision_time:
            raise ValueError("signal uses data newer than its decision time")


@dataclass
class Decision:
    """Complete desired book: symbols not listed are to be closed."""
    signals: list[Signal] = field(default_factory=list)
    atomic: bool = False            # hedged book: refuse all new risk if one leg fails
    band: float = 0.0               # skip weight changes smaller than this
    diagnostics: dict = field(default_factory=dict)


@dataclass
class BookState:
    equity: float
    positions: dict[str, float]


class Strategy(ABC):
    id: str
    exec_panel: str                 # panel that prices this strategy's fills
    live_delay = pd.Timedelta(0)    # extra wait in live modes
    data_delay = pd.Timedelta(0)    # feed delay: at time t the strategy sees bars up to t - data_delay

    @abstractmethod
    def schedule(self, s: Session) -> list[pd.Timestamp]: ...

    @abstractmethod
    def decide(self, view: MarketView, now: pd.Timestamp, s: Session, book: BookState) -> Decision | None:
        """None means 'leave the book alone'."""

    def must_be_flat(self, s: Session) -> pd.Timestamp | None:
        """Deadline by which an intraday strategy may hold nothing."""
        return None

    def get_state(self) -> dict:
        return {}

    def set_state(self, state: dict):
        pass
