"""Market-wide data for the opening range breakout.

The universe comes from asking for yearly bars of every possible ticker of one
to four letters, because the broker's asset list leaves out many delisted
companies. A company that changed its ticker appears under its latest one.
Downloads resume: finished pieces are kept in var/data/orb/parts.
"""
from __future__ import annotations

import itertools
import string
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from qtp.config import var_dir
from qtp.data.calendar import NY, default_calendar

MAX_SYMBOLS = 1800                  # longest URL the data service accepts comfortably
COLS = ["symbol", "t", "open", "high", "low", "close", "volume"]


def folder(cfg, *p):
    return var_dir(cfg, "data", "orb", *p)


def _bars(api, symbols, timeframe, start, end, feed, adjustment):
    rows = [(s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"])
            for s, b in api.bars(symbols, timeframe, start, end, feed, adjustment)]
    df = pd.DataFrame(rows, columns=COLS)
    df["t"] = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).as_unit("ns")
    return df


def _pieces(cfg, kind, jobs, work, log, join=True):
    """Run jobs {name: argument} in parallel and keep every result on disk."""
    d = folder(cfg, "parts", kind)
    todo = {k: v for k, v in jobs.items() if not (d / f"{k}.parquet").exists()}

    def one(kv):
        df = work(kv[1])
        tmp = d / f"{kv[0]}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(d / f"{kv[0]}.parquet")

    with ThreadPoolExecutor(6) as ex:
        for n, _ in enumerate(ex.map(one, todo.items()), 1):
            if n % 100 == 0 or n == len(todo):
                log(f"  {kind}: {n}/{len(todo)}")
    return pd.concat([pd.read_parquet(d / f"{k}.parquet") for k in jobs], ignore_index=True) if join else None


def all_tickers():
    for n in (1, 2, 3, 4):
        for x in itertools.product(string.ascii_uppercase, repeat=n):
            yield "".join(x)


def universe(cfg, api, start, end, log=print) -> list[str]:
    f = folder(cfg) / "universe.parquet"
    if not f.exists():
        t = list(all_tickers())
        jobs = {f"{k:06d}": t[k:k + MAX_SYMBOLS] for k in range(0, len(t), MAX_SYMBOLS)}
        df = _pieces(cfg, "universe", jobs, lambda s: _bars(api, s, "12Month", start, end, "sip", "raw"), log)
        df.to_parquet(f, index=False)
    df = pd.read_parquet(f)
    # loose on purpose: nothing that could ever meet the paper's filters is dropped
    ok = (df["high"] > 5) & (df["volume"] > 2e6)
    return sorted(df.loc[ok, "symbol"].unique())


def daily(cfg, api, symbols, start, end, adjustment, log=print) -> pd.DataFrame:
    f = folder(cfg) / f"daily_{adjustment}.parquet"
    if not f.exists():
        jobs = {f"{k:06d}": symbols[k:k + 40] for k in range(0, len(symbols), 40)}
        df = _pieces(cfg, f"daily_{adjustment}", jobs,
                     lambda s: _bars(api, s, "1Day", start, end, "sip", adjustment), log)
        df["t"] = pd.DatetimeIndex(df["t"]).tz_convert(NY).normalize().tz_localize(None)
        df.drop_duplicates(["symbol", "t"]).to_parquet(f, index=False)
    return pd.read_parquet(f)


def features(raw: pd.DataFrame, split: pd.DataFrame, n: int) -> pd.DataFrame:
    """Average volume and ATR of the n sessions BEFORE each day, expressed in that
    day's share units, so that a split does not distort them. No row uses its own day."""
    d = raw.merge(split, on=["symbol", "t"], suffixes=("", "_s")).sort_values(["symbol", "t"])
    g = d.groupby("symbol", sort=False)
    k = d["open"] / d["open_s"]                         # raw price per split-adjusted price
    pc = g["close_s"].shift(1)
    tr = np.fmax(d["high_s"], pc) - np.fmin(d["low_s"], pc)     # a first day has no previous close
    before = lambda x: x.groupby(d["symbol"], sort=False).transform(
        lambda v: v.shift(1).rolling(n, min_periods=n).mean())
    d["atr"], d["avg_volume"] = before(tr) * k, before(d["volume_s"]) / k
    d["k"] = k
    return d[["symbol", "t", "open", "close", "volume", "atr", "avg_volume", "k"]].reset_index(drop=True)


def eligible(f: pd.DataFrame, c: dict) -> pd.DataFrame:
    return f[(f["open"] > c["min_price"]) & (f["avg_volume"] >= c["min_avg_volume"]) & (f["atr"] > c["min_atr"])]


def opening_bars(cfg, api, elig: pd.DataFrame, n: int, feed: str, start, end, log=print) -> pd.DataFrame:
    """First five-minute bar of every stock that is eligible on the day or within
    the next n sessions (its volume is then needed as history)."""
    f = folder(cfg) / f"open5_{feed}.parquet"
    if not f.exists():
        ss = default_calendar().between(start, end)
        by = elig.groupby("t")["symbol"].agg(set).to_dict()
        sets = [by.get(s.date, set()) for s in ss]
        iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")

        def work(j):
            s, names = j
            return pd.concat([_bars(api, names[k:k + MAX_SYMBOLS], "5Min", iso(s.open),
                                    iso(s.open + pd.Timedelta(seconds=299)), feed, "raw")
                              for k in range(0, len(names), MAX_SYMBOLS)], ignore_index=True)

        jobs = {str(s.date.date()): (s, sorted(set().union(*sets[i:i + n + 1]))) for i, s in enumerate(ss)
                if any(sets[i:i + n + 1])}
        _pieces(cfg, f"open5_{feed}", jobs, work, log).to_parquet(f, index=False)
    return pd.read_parquet(f)


def minute_bars(cfg, api, picks: pd.DataFrame, log=print) -> None:
    """Whole-session one-minute consolidated bars of the chosen stocks, one file a day."""
    cal = default_calendar()
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    jobs = {}
    for t, g in picks.groupby("t"):
        s = cal.session(t)
        jobs[str(t.date())] = (s, sorted(set(g["symbol"])))
    _pieces(cfg, "min1", jobs, lambda j: _bars(api, j[1], "1Min", iso(j[0].open),
                                               iso(j[0].close - pd.Timedelta(seconds=1)), "sip", "raw"), log,
            join=False)
