"""Exchange sessions. Source: Alpaca's calendar endpoint, cached in
config/sessions.csv (exchange-local date, open, close), so that research and
tests run offline. Times become timezone-aware and follow US daylight saving."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from qtp.config import ROOT

NY = "America/New_York"
FILE = ROOT / "config" / "sessions.csv"


@dataclass(frozen=True)
class Session:
    date: pd.Timestamp          # naive exchange-local date
    open: pd.Timestamp          # UTC
    close: pd.Timestamp         # UTC

    @property
    def early_close(self) -> bool:
        return (self.close - self.open) < pd.Timedelta(hours=6, minutes=30)


class Calendar:
    def __init__(self, df: pd.DataFrame):
        d = pd.to_datetime(df["date"])
        loc = lambda col: pd.DatetimeIndex(
            pd.to_datetime(df["date"].astype(str) + " " + df[col].astype(str))
        ).tz_localize(NY).tz_convert("UTC").as_unit("ns")
        self.dates = pd.DatetimeIndex(d).as_unit("ns")
        self.opens, self.closes = loc("open"), loc("close")
        if not (self.dates.is_monotonic_increasing and self.dates.is_unique):
            raise ValueError("calendar dates must be unique and sorted")

    def __len__(self):
        return len(self.dates)

    def at(self, i: int) -> Session:
        return Session(self.dates[i], self.opens[i], self.closes[i])

    def session(self, date) -> Session | None:
        i = self.dates.get_indexer([pd.Timestamp(date).normalize()])[0]
        return None if i < 0 else self.at(i)

    def previous(self, date) -> Session:
        i = self.dates.searchsorted(pd.Timestamp(date).normalize(), side="left") - 1
        if i < 0:
            raise ValueError("no earlier session in the calendar")
        return self.at(i)

    def between(self, start, end) -> list[Session]:
        a = self.dates.searchsorted(pd.Timestamp(start), side="left")
        b = self.dates.searchsorted(pd.Timestamp(end), side="right")
        return [self.at(i) for i in range(a, b)]

    def next_after(self, ts: pd.Timestamp) -> Session:
        """First session whose close is after ts."""
        i = self.closes.searchsorted(ts, side="right")
        if i >= len(self):
            raise ValueError("calendar ends before requested time; refresh it")
        return self.at(i)


@lru_cache(maxsize=1)
def default_calendar() -> Calendar:
    return Calendar(pd.read_csv(FILE, dtype=str))
