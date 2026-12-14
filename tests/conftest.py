"""Synthetic data only. No test touches the network, real keys or real state."""
import copy

import numpy as np
import pandas as pd
import pytest
import requests

from qtp.config import load
from qtp.data.calendar import default_calendar
from qtp.data.panel import Panel


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted in a test")
    monkeypatch.setattr(requests.Session, "request", refuse)
    for v in ("APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_API_BASE_URL", "QTP_ALPACA_BASE_URL", "ALPACA_PAPER",
              "QTP_ALPACA_API_KEY", "QTP_ALPACA_SECRET_KEY",
              *(f"QTP_{a}_ALPACA_{b}_KEY" for a in ("DM", "IM", "SA") for b in ("API", "SECRET")),
              "ALPACA_API_KEY", "ALPACA_SECRET_KEY",
              "PATTERN_ALPACA_API_KEY", "PATTERN_ALPACA_SECRET_KEY"):
        monkeypatch.delenv(v, raising=False)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load())
    c["paths"]["var"] = str(tmp_path / "var")
    c["costs"]["use_measured_spreads"] = False
    return c


def daily_panel(symbols, start="2015-01-02", n=800, seed=0, drift=0.0):
    rng, cal = np.random.default_rng(seed), default_calendar()
    i = cal.dates.searchsorted(pd.Timestamp(start))
    r = rng.normal(drift, 0.01, (n, len(symbols)))
    c = 100 * np.exp(np.cumsum(r, 0))
    o = np.vstack([np.full((1, len(symbols)), 100.0), c[:-1]]) * np.exp(rng.normal(0, 0.002, c.shape))
    hi, lo = np.maximum(o, c) * 1.003, np.minimum(o, c) * 0.997
    return Panel(cal.opens[i:i + n], cal.closes[i:i + n], list(symbols),
                 dict(open=o, high=hi, low=lo, close=c, volume=np.full(c.shape, 5e7)))


def minute_panels(start="2024-01-02", n=80, beta=0.5, noise=1e-4, seed=0):
    """SPY-like minute data in which the late return is beta x the early return."""
    rng, cal = np.random.default_rng(seed), default_calendar()
    i = cal.dates.searchsorted(pd.Timestamp(start))
    starts, cl, dclose = [], [], []
    last, truth = 100.0, []
    for k in range(i, i + n):
        s = cal.at(k)
        m = int((s.close - s.open) / pd.Timedelta(minutes=1))
        early = rng.normal(0, 0.005)
        late = beta * early + rng.normal(0, noise)
        lp = np.concatenate([np.full(30, np.log1p(early)) + rng.normal(0, 1e-5, 30) * np.r_[np.ones(29), 0],
                             np.full(m - 60, np.log1p(early)),
                             np.log1p(early) + np.log1p(late) * np.arange(1, 31) / 30])
        p = last * np.exp(lp)
        starts += list(pd.date_range(s.open, periods=m, freq="1min"))
        cl.append(p)
        last = p[-1]
        dclose.append(last)
        truth.append((s.date, early, late))
    c = np.concatenate(cl)[:, None]
    o = np.vstack([c[:1], c[:-1]])
    st = pd.DatetimeIndex(starts)
    mn = Panel(st, st + pd.Timedelta(minutes=1), ["SPY"], dict(open=o, high=np.maximum(o, c), low=np.minimum(o, c),
                                                              close=c, volume=np.full(c.shape, 1e6)))
    d = np.array(dclose)[:, None]
    dy = Panel(cal.opens[i:i + n], cal.closes[i:i + n], ["SPY"],
               dict(open=d, high=d, low=d, close=d, volume=np.full(d.shape, 1e9), next_factor=np.ones(d.shape)))
    return {"min1": mn, "daily": dy}, pd.DataFrame(truth, columns=["date", "early", "late"]).set_index("date")


def bar15_panel(stocks, etfs, start="2023-01-03", days=40, seed=0, half_life=20, ou_sd=0.01):
    """Stocks = market + sector factors + OU residual; ETFs = the factors."""
    from qtp.strategies.statistical_arbitrage.ou import simulate
    rng, cal = np.random.default_rng(seed), default_calendar()
    i = cal.dates.searchsorted(pd.Timestamp(start))
    grid = np.concatenate([pd.date_range(cal.opens[k], cal.closes[k] - pd.Timedelta(minutes=15), freq="15min").asi8
                           for k in range(i, i + days)])
    g = pd.DatetimeIndex(grid, tz="UTC")
    T, n, p = len(g), len(stocks), len(etfs)
    F = rng.normal(0, 0.0015, (T, p))
    load_ = np.abs(rng.normal(0, 0.4, (n, p)))
    load_[:, 0] += 1
    k = np.log(2) / half_life
    X = np.column_stack([simulate(k, 0, ou_sd * np.sqrt(2 * k), 1, T, rng=rng) for _ in range(n)])
    c = 100 * np.exp(np.hstack([np.cumsum(F @ load_.T, 0) + X, np.cumsum(F, 0)]))
    o = np.vstack([c[:1], c[:-1]])
    return Panel(g, g + pd.Timedelta(minutes=15), [*stocks, *etfs],
                 dict(open=o, high=np.maximum(o, c), low=np.minimum(o, c), close=c, volume=np.full(c.shape, 5e6))), X
