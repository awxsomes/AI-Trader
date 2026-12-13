"""In-memory bar panels with an explicit availability time per row.

Bar convention: `start` is when the bar begins and `end` when it finishes. A row
may only be read once `end` has passed; `MarketView` enforces this for every
strategy in every mode, which is the platform's main defence against look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Panel:
    start: pd.DatetimeIndex      # UTC
    end: pd.DatetimeIndex        # UTC, increasing
    symbols: list[str]
    fields: dict[str, np.ndarray]    # name -> (T, N)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.start = pd.DatetimeIndex(self.start).as_unit("ns")
        self.end = pd.DatetimeIndex(self.end).as_unit("ns")
        if self.start.tz is None or self.end.tz is None:
            raise ValueError("panel times must be timezone-aware")
        if not (self.end.is_monotonic_increasing and self.end.is_unique):
            raise ValueError("panel times must be unique and increasing")
        shape = (len(self.end), len(self.symbols))
        for k, v in self.fields.items():
            if v.shape != shape:
                raise ValueError(f"{k}: shape {v.shape}, expected {shape}")
        self.col = {s: i for i, s in enumerate(self.symbols)}
        self._start_ns, self._end_ns = self.start.asi8, self.end.asi8

    def rows_available(self, now: pd.Timestamp) -> int:
        return int(np.searchsorted(self._end_ns, pd.Timestamp(now).as_unit("ns").value, side="right"))

    def first_start_at_or_after(self, t: pd.Timestamp) -> int:
        return int(np.searchsorted(self._start_ns, pd.Timestamp(t).as_unit("ns").value, side="left"))

    def select(self, symbols) -> "Panel":
        idx = [self.col[s] for s in symbols]
        return Panel(self.start, self.end, list(symbols),
                     {k: v[:, idx] for k, v in self.fields.items()}, self.meta)


class MarketView:
    """Read access to panels, truncated at `now`."""

    def __init__(self, panels: dict[str, Panel], now: pd.Timestamp | None = None):
        self._panels, self.now = panels, now

    def symbols(self, name: str) -> list[str]:
        return self._panels[name].symbols

    def count(self, name: str) -> int:
        return self._panels[name].rows_available(self.now)

    def history(self, name: str, fld: str, n: int | None = None) -> np.ndarray:
        k = self.count(name)
        return self._panels[name].fields[fld][max(0, k - n) if n else 0:k]

    def ends(self, name: str, n: int | None = None) -> pd.DatetimeIndex:
        k = self.count(name)
        return self._panels[name].end[max(0, k - n) if n else 0:k]

    def starts(self, name: str, n: int | None = None) -> pd.DatetimeIndex:
        k = self.count(name)
        return self._panels[name].start[max(0, k - n) if n else 0:k]

    def last_price(self, name: str) -> dict[str, float]:
        c = self.history(name, "close", 40)
        out = {}
        for j, s in enumerate(self.symbols(name)):
            v = c[:, j][np.isfinite(c[:, j])]
            if len(v):
                out[s] = float(v[-1])
        return out
