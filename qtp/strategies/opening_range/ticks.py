"""Settles with individual consolidated trades what one-minute bars cannot show:
was the stop touched after the entry in the same minute, and what would a stop
order really have been filled at."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

# sale conditions that do not set the high or low, so they cannot trigger a stop order
SKIP = set("IWZUTHVPCNRB47MQ9G")
MIN = pd.Timedelta(minutes=1)


def _iso(t):
    return pd.Timestamp(t).isoformat().replace("+00:00", "Z")


def prints(api, symbol, start, end):
    """(times in ns, prices) of regular trades."""
    q, t, p = {"start": _iso(start), "end": _iso(end), "feed": "sip", "limit": 10000}, [], []
    while True:
        r = api.call("GET", f"/v2/stocks/{symbol}/trades", params=q)
        for x in r.get("trades") or []:
            if not SKIP & set(x.get("c") or []):
                t.append(x["t"])
                p.append(x["p"])
        if not r.get("next_page_token"):
            return pd.DatetimeIndex(pd.to_datetime(t, utc=True, format="ISO8601")).as_unit("ns"), np.array(p, float)
        q["page_token"] = r["next_page_token"]


def stopped_after_entry(p, side, level, dist):
    """True or False, or None when the trades never reach the entry level."""
    p = side * np.asarray(p, float)
    hit = np.flatnonzero(p >= side * level)
    if not len(hit):
        return None
    i = hit[0]
    return bool((p[i:] <= p[i] - dist).any())


def settle(api, tr: pd.DataFrame, stop_atr: float, log=print) -> pd.DataFrame:
    """One row per trade; the true one of the best and worst case where they differ."""
    k = ["t", "symbol"]
    b, w = (tr[tr["mode"] == m].set_index(k) for m in ("best", "worst"))
    diff = b.index[(b["exit"] != w["exit"].reindex(b.index))]

    def one(i):
        r = b.loc[i]
        _, p = prints(api, i[1], r["entry_time"], r["entry_time"] + MIN - pd.Timedelta(microseconds=1))
        return i, stopped_after_entry(p, r["side"], r["level"], stop_atr * r["atr"])

    with ThreadPoolExecutor(6) as ex:
        res = []
        for n, x in enumerate(ex.map(one, diff), 1):
            res.append(x)
            if n % 250 == 0 or n == len(diff):
                log(f"  settled {n}/{len(diff)}")
    out, unknown = b.copy(), 0
    for i, s in res:
        if s or s is None:                              # unknown counts as stopped
            out.loc[i, ["exit"]] = w.loc[i, "exit"]
            out.loc[i, "exit_time"] = w.loc[i, "exit_time"]
            unknown += s is None
    log(f"  {len(diff)} unclear: {sum(bool(s) for _, s in res)} stopped, {unknown} unknown")
    return out.assign(mode="settled").reset_index()


def slippage(api, tr: pd.DataFrame, stop_atr: float, n=500, seed=1) -> pd.DataFrame:
    """Entry and exit shortfall in bps against the simulated price, from quotes in
    force 0.2 s after the trigger. Positive is a cost."""
    x = tr.sample(min(n, len(tr)), random_state=seed)

    def far(symbol, at, buy):
        for v in api.quotes(symbol, _iso(at + pd.Timedelta(milliseconds=200)), _iso(at + pd.Timedelta(seconds=20)), limit=5):
            if v["bp"] > 0 and v["ap"] >= v["bp"]:
                return v["ap"] if buy else v["bp"]

    def trigger(symbol, minute, up, level):
        t, p = prints(api, symbol, minute, minute + MIN - pd.Timedelta(microseconds=1))
        hit = np.flatnonzero(p >= level if up else p <= level)
        return t[hit[0]] if len(hit) else None

    def one(r):
        a = trigger(r.symbol, r.entry_time, r.side > 0, r.level)
        if a is None:
            return None
        e = far(r.symbol, a, r.side > 0)
        stop = r.entry - r.side * stop_atr * r.atr
        stopped = r.side * (r.exit - stop) <= 1e-9
        z = trigger(r.symbol, r.exit_time, r.side < 0, stop) if stopped else r.exit_time + MIN - pd.Timedelta(seconds=1)
        if z is not None and stopped and z < a:
            z = a
        x_ = far(r.symbol, z, r.side < 0) if z is not None else None
        if e is None or x_ is None:
            return None
        return dict(stopped=stopped, entry_bps=r.side * (e - r.entry) / r.entry * 1e4,
                    exit_bps=r.side * (r.exit - x_) / r.exit * 1e4)

    with ThreadPoolExecutor(6) as ex:
        return pd.DataFrame([v for v in ex.map(one, list(x.itertuples())) if v])
