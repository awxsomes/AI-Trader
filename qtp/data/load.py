"""Cached datasets -> the panels each strategy reads."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from qtp.config import ROOT, var_dir
from qtp.data.acquire import daily_panel, intraday_panel, read_dataset
from qtp.data.panel import Panel


def deep_momentum_panels(cfg, dataset="daily_yahoo") -> dict[str, Panel]:
    df, meta = read_dataset(cfg, dataset)
    return {"daily": daily_panel(df, meta, [s for s in cfg["deep_momentum"]["universe"] if s in set(df["symbol"])])}


def frames(panel: Panel) -> dict[str, pd.DataFrame]:
    """Panel fields as DataFrames indexed by session date (for training)."""
    d = panel.end.tz_convert("America/New_York").normalize().tz_localize(None)
    return {k: pd.DataFrame(v, index=d, columns=panel.symbols) for k, v in panel.fields.items()}


def adjustment_panel(raw: pd.DataFrame, adj: pd.DataFrame, meta: dict, symbols: list[str]) -> Panel:
    """Raw official closes plus `next_factor`: what the prior close must be
    multiplied by to compare it with the next session's prices. It differs from
    1 only when a split or dividend takes effect at the next open, which is
    announced in advance. For the newest row it is the total adjustment the
    vendor already applies to that close."""
    p, q = daily_panel(raw, meta, symbols), daily_panel(adj, meta, symbols)
    if not p.end.equals(q.end):
        raise ValueError("raw and adjusted datasets cover different sessions")
    f = q.fields["close"] / p.fields["close"]
    # vendor prices are rounded to cents; ratios inside rounding error mean "no event"
    nxt = np.vstack([f[:-1] / f[1:], f[-1:]])
    tol = np.vstack([1.2e-2 / q.fields["close"][:-1] + 1.2e-2 / q.fields["close"][1:],
                     1.2e-2 / q.fields["close"][-1:]])
    nxt = np.where(np.abs(nxt - 1) <= tol, 1.0, nxt)
    return Panel(p.start, p.end, p.symbols, {**p.fields, "next_factor": nxt}, meta)


def intraday_panels(cfg, symbol=None, start=None, end=None) -> dict[str, Panel]:
    s = symbol or cfg["intraday_momentum"]["symbol"]
    df, meta = read_dataset(cfg, f"min1_{s}")
    raw, m = read_dataset(cfg, "daily_etf_raw")
    adj, _ = read_dataset(cfg, "daily_etf_all")
    return {"min1": intraday_panel(df, meta, 1, [s], start, end), "daily": adjustment_panel(raw, adj, m, [s])}


def statarb_universe(cfg) -> list[str]:
    return json.loads((var_dir(cfg, "data") / "statarb_universe.json").read_text())


def apply_spinoffs(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Scale prices before each listed date. Alpaca adjusts for splits and
    dividends but missed these spin-offs; the factors make the day's return
    agree with Yahoo's adjusted series."""
    df = df.copy()
    for r in table.itertuples():
        cut = pd.Timestamp(r.date, tz="America/New_York")
        rows = (df["symbol"] == r.symbol) & (df["t"] < cut)
        df.loc[rows, ["open", "high", "low", "close"]] *= r.factor
    return df


def statarb_panels(cfg, start=None, end=None) -> dict[str, Panel]:
    df, meta = read_dataset(cfg, "min15_statarb")
    df = apply_spinoffs(df, pd.read_csv(ROOT / "config" / "spinoff_adjustments.csv"))
    return {"min15": intraday_panel(df, meta, 15, meta["symbols"], start, end)}
