"""Download and cache research data. Every dataset has a JSON sidecar naming its
source, feed and adjustment, and feeds are never combined in one dataset."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from qtp.config import ROOT, var_dir
from qtp.data.calendar import FILE as CAL_FILE, NY, Calendar, default_calendar
from qtp.data.panel import Panel
from qtp.data.quality import DataQualityError, check_long_bars

FIELDS = ["open", "high", "low", "close", "volume"]


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def refresh_calendar(trading_api, start="2004-01-01", end="2028-12-31"):
    rows = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        rows += trading_api.call("GET", "/v2/calendar", params={"start": f"{y}-01-01", "end": f"{y}-12-31"})
    df = pd.DataFrame(rows)[["date", "open", "close"]].drop_duplicates("date").sort_values("date")
    df = df[(df.date >= start) & (df.date <= end)]
    Calendar(df)                                    # validates
    df.to_csv(CAL_FILE, index=False)
    default_calendar.cache_clear()
    return len(df)


def _write(cfg, name, df, meta):
    d = var_dir(cfg, "data")
    tmp = d / f"{name}.tmp"
    df.to_parquet(tmp, index=False)
    tmp.replace(d / f"{name}.parquet")
    meta = {**meta, "rows": len(df), "downloaded_at": utcnow().isoformat()}
    (d / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


def read_dataset(cfg, name) -> tuple[pd.DataFrame, dict]:
    d = var_dir(cfg, "data")
    f = d / f"{name}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"dataset '{name}' missing; run: python -m qtp data --what all")
    return pd.read_parquet(f), json.loads((d / f"{name}.json").read_text())


def fetch_bars(api, symbols, timeframe, start, end, feed, adjustment) -> pd.DataFrame:
    rows = [(s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"])
            for s, b in api.bars(symbols, timeframe, start, end, feed, adjustment)]
    df = pd.DataFrame(rows, columns=["symbol", "t"] + FIELDS)
    df["t"] = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).as_unit("ns")
    return df


def _regular_hours(df, cal: Calendar, minutes: int) -> pd.DataFrame:
    """Keep bars lying fully inside the actual session (handles early closes)."""
    i = cal.opens.searchsorted(pd.DatetimeIndex(df["t"]), side="right") - 1
    ok = i >= 0
    i = np.clip(i, 0, None)
    ok &= (pd.DatetimeIndex(df["t"]) + pd.Timedelta(minutes=minutes)) <= cal.closes[i]
    return df[ok]


def download_intraday(cfg, api, name, symbols, minutes, start, end=None, feed="sip",
                      adjustment="all", batch=1, log=print):
    # one symbol per request: multi-symbol pages hold far fewer bars
    cal = default_calendar()
    end = pd.Timestamp(end, tz="UTC") if end else utcnow() - pd.Timedelta(minutes=cfg["data"]["sip_delay_minutes"])
    edges = list(pd.date_range(pd.Timestamp(start, tz="UTC"), end, freq="6MS"))
    edges = sorted({pd.Timestamp(start, tz="UTC"), *edges, end})
    jobs = [(a, b, symbols[k:k + batch]) for a, b in zip(edges[:-1], edges[1:])
            for k in range(0, len(symbols), batch)]
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")

    def work(j):
        a, b, syms = j
        df = fetch_bars(api, syms, f"{minutes}Min", iso(a), iso(b - pd.Timedelta(seconds=1)), feed, adjustment)
        return _regular_hours(df, cal, minutes)

    parts = []
    with ThreadPoolExecutor(6) as ex:
        for n, p in enumerate(ex.map(work, jobs), 1):
            parts.append(p)
            if n % 40 == 0 or n == len(jobs):
                log(f"  {name}: {n}/{len(jobs)} requests done")
    res = check_long_bars(pd.concat(parts, ignore_index=True))
    return _write(cfg, name, res["clean"], {
        "source": "alpaca", "feed": feed, "adjustment": adjustment, "minutes": minutes,
        "symbols": symbols, "start": start, "end": str(end), "timestamp": "bar start, UTC",
        "duplicates_removed": res["duplicates"], "invalid_removed": res["invalid"]})


def download_daily_alpaca(cfg, api, name, symbols, start, adjustment="all", feed="sip", batch=20):
    end = (utcnow() - pd.Timedelta(minutes=cfg["data"]["sip_delay_minutes"])).strftime("%Y-%m-%dT%H:%M:%SZ")
    df = pd.concat([fetch_bars(api, symbols[k:k + batch], "1Day", start, end, feed, adjustment)
                    for k in range(0, len(symbols), batch)], ignore_index=True)
    df["t"] = pd.DatetimeIndex(df["t"]).tz_convert(NY).normalize().tz_localize(None)
    res = check_long_bars(df)
    return _write(cfg, name, res["clean"], {
        "source": "alpaca", "feed": feed, "adjustment": adjustment, "symbols": symbols, "start": start,
        "timestamp": "exchange-local session date",
        "duplicates_removed": res["duplicates"], "invalid_removed": res["invalid"]})


def download_daily_yahoo(cfg, name, symbols, start, log=print):
    import yfinance as yf
    parts = []
    for s in symbols:
        d = yf.download(s, start=start, auto_adjust=True, progress=False, multi_level_index=False)
        if d is None or d.empty:
            log(f"  yahoo: no data for {s}")
            continue
        d = d.rename(columns=str.lower).reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        d["symbol"], d["t"] = s, pd.to_datetime(d["date"]).dt.normalize()
        parts.append(d[["symbol", "t"] + FIELDS])
    df = pd.concat(parts, ignore_index=True)
    # tiny rounding from back-adjustment can put high/low just inside open/close
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)
    res = check_long_bars(df)
    return _write(cfg, name, res["clean"], {
        "source": "yahoo", "feed": "consolidated (vendor)", "adjustment": "all", "symbols": symbols,
        "start": start, "timestamp": "exchange-local session date",
        "duplicates_removed": res["duplicates"], "invalid_removed": res["invalid"]})


# --- long tables -> panels ---------------------------------------------------

def _pivot(df, times, symbols):
    r = pd.Index(times).get_indexer(df["t"])
    c = pd.Index(symbols).get_indexer(df["symbol"])
    ok = (r >= 0) & (c >= 0)
    out = {}
    for f in FIELDS:
        a = np.full((len(times), len(symbols)), np.nan)
        a[r[ok], c[ok]] = df[f].to_numpy(float)[ok]
        out[f] = a
    return out


def daily_panel(df, meta, symbols=None, completed_before: pd.Timestamp | None = None) -> Panel:
    """Daily rows run from session open to close; today's unfinished bar is
    excluded by its `end` time, not by luck."""
    cal = default_calendar()
    symbols = symbols or [s for s in meta["symbols"] if s in set(df["symbol"])]
    days = pd.DatetimeIndex(sorted(df["t"].unique())).as_unit("ns")
    idx = cal.dates.get_indexer(days)
    days, idx = days[idx >= 0], idx[idx >= 0]
    df = df.assign(t=pd.DatetimeIndex(df["t"]).as_unit("ns"))
    p = Panel(cal.opens[idx], cal.closes[idx], symbols, _pivot(df, days, symbols), meta)
    if completed_before is not None:
        k = p.rows_available(completed_before)
        p = Panel(p.start[:k], p.end[:k], symbols, {f: v[:k] for f, v in p.fields.items()}, meta)
    return p


def intraday_panel(df, meta, minutes, symbols=None, start=None, end=None) -> Panel:
    """Full regular-session grid; missing bars appear as NaN, never skipped."""
    cal = default_calendar()
    symbols = symbols or meta["symbols"]
    t = pd.DatetimeIndex(df["t"])
    lo = pd.Timestamp(start) if start else t.min().tz_convert(NY).normalize().tz_localize(None)
    hi = pd.Timestamp(end) if end else t.max().tz_convert(NY).normalize().tz_localize(None)
    step = pd.Timedelta(minutes=minutes)
    grid = np.concatenate([pd.date_range(s.open, s.close - step, freq=step).asi8
                           for s in cal.between(lo, hi)])
    grid = pd.DatetimeIndex(grid, tz="UTC").as_unit("ns")
    if not len(grid):
        raise DataQualityError("no sessions in range")
    return Panel(grid, grid + step, symbols, _pivot(df, grid, symbols), meta)


LIQUID_STOCKS_FILE = ROOT / "config" / "statarb_candidates.txt"


def select_universe(cfg, daily: pd.DataFrame, asof: str, n: int) -> list[str]:
    """Top-n by median dollar volume over the 252 sessions before `asof`,
    requiring a complete history in that window. Uses no later information,
    but candidates are today's index members (survivorship bias remains)."""
    d = daily[daily["t"] < pd.Timestamp(asof)]
    days = np.sort(d["t"].unique())[-252:]
    d = d[d["t"] >= days[0]].assign(dv=lambda x: x["close"] * x["volume"])
    g = d.groupby("symbol")["dv"].agg(["median", "count"])
    g = g[g["count"] >= len(days) * 0.99].sort_values("median", ascending=False)
    return sorted(g.index[:n])


def spread_sample(cfg, api, symbols, days=12, log=print) -> dict:
    """Median quoted half-spread (bps) at 10:30, 13:00 and 15:30 ET on recent
    sessions, from consolidated quotes. Used by the cost model; applying recent
    spreads to earlier years is an approximation."""
    cal, now = default_calendar(), utcnow()
    k = cal.closes.searchsorted(now) - 2
    sess = [s for s in (cal.at(k - 5 * j) for j in range(days // 3)) if not s.early_close]
    out = {}

    def one(s):
        v = []
        for x in sess:
            for m in (60, 210, 360):
                a = x.open + pd.Timedelta(minutes=m)
                for q in api.quotes(s, a.isoformat().replace("+00:00", "Z"),
                                    (a + pd.Timedelta(seconds=20)).isoformat().replace("+00:00", "Z"), limit=100):
                    if q["bp"] > 0 and q["ap"] >= q["bp"]:
                        v.append((q["ap"] - q["bp"]) / (q["ap"] + q["bp"]) * 1e4)
        return s, (float(np.median(v)), len(v)) if v else None

    with ThreadPoolExecutor(6) as ex:
        for s, r in ex.map(one, symbols):
            if r:
                out[s] = {"half_spread_bps": round(r[0], 3), "quotes": r[1]}
    (var_dir(cfg, "data") / "spreads.json").write_text(json.dumps(
        {"feed": "sip", "sampled_at": str(now), "sessions": [str(s.date.date()) for s in sess], "symbols": out}, indent=1))
    log(f"  spreads sampled for {len(out)} symbols")
    return out


def download_all(cfg, what="all", log=print):
    """The complete research data set. Re-running replaces each dataset."""
    from qtp.execution.alpaca_api import DataAPI
    api = DataAPI.from_env()
    log(f"market data via {api.source}; feed {cfg['data']['history_feed']}")
    feed = cfg["data"]["history_feed"]
    dm, im, sa, d = cfg["deep_momentum"], cfg["intraday_momentum"], cfg["statistical_arbitrage"], cfg["data"]
    etfs = sorted(set(dm["universe"]) | set(sa["hedge_etfs"]) | {"BIL", im["symbol"], *im["robustness_symbols"]})
    if what in ("all", "daily"):
        download_daily_yahoo(cfg, "daily_yahoo", etfs, d["daily_start"], log)
        for adj in ("all", "split", "raw"):
            download_daily_alpaca(cfg, api, f"daily_etf_{adj}", etfs, d["intraday_start"], adj, feed)
        log("  daily ETF bars done")
    if what in ("all", "intraday"):
        for s in [im["symbol"], *im["robustness_symbols"]]:
            download_intraday(cfg, api, f"min1_{s}", [s], 1, d["intraday_start"], feed=feed, adjustment="raw", log=log)
    if what in ("all", "statarb"):
        cand = [t.replace("-", ".") for t in LIQUID_STOCKS_FILE.read_text().split()]
        download_daily_alpaca(cfg, api, "daily_stock_all", cand, "2018-01-01", "all", feed, batch=50)
        uni = select_universe(cfg, read_dataset(cfg, "daily_stock_all")[0], cfg["periods"]["development"][0], sa["universe_size"])
        syms = uni + [s for s in sa["hedge_etfs"] if s not in uni]
        download_intraday(cfg, api, "min15_statarb", syms, 15, d["statarb_start"], feed=feed, adjustment="all", log=log)
        (var_dir(cfg, "data") / "statarb_universe.json").write_text(json.dumps(uni))
    if what in ("all", "spreads"):
        uni = json.loads((var_dir(cfg, "data") / "statarb_universe.json").read_text())
        spread_sample(cfg, api, sorted({*etfs, *uni}), log=log)
