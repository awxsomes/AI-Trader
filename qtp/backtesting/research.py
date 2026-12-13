"""Experiment protocol.

select : every variant runs on the development period; the choice for each
         strategy uses development results only and is written to
         config/frozen.json with a fingerprint of the settings.
final  : runs the frozen choices and the fixed baselines on the final test
         period. It refuses to run without the freeze file, and reports every
         later re-run so that repeated peeking is visible.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from qtp.analytics.metrics import deflated_sharpe, sharpe, summary
from qtp.backtesting.costs import CostModel
from qtp.backtesting.engine import Backtester
from qtp.config import ROOT, fingerprint, var_dir, with_overrides
from qtp.data.load import (deep_momentum_panels, frames, intraday_panels, statarb_panels, statarb_universe)
from qtp.strategies.deep_momentum.strategy import DeepMomentum
from qtp.strategies.intraday_momentum.strategy import IntradayMomentum
from qtp.strategies.statistical_arbitrage.strategy import StatArb

FROZEN = ROOT / "config" / "frozen.json"
DM, IM, SA = "deep_momentum", "intraday_momentum", "statistical_arbitrage"
AL = dict(entry=1.25, exit=0.5)                 # Avellaneda-Lee open/close cut-offs

# name -> (config overrides, may it be selected?, description)
VARIANTS = {
    DM: {"long_only": ({}, False, "benchmark: X=1, volatility scaled"),
         "sign": ({}, True, "Moskowitz et al. sign of 12-month return"),
         "macd": ({}, True, "Baz et al. MACD"),
         "lstm": ({}, True, "LSTM, paper features, gross Sharpe loss"),
         "lstm_cost": ({}, True, "LSTM, paper features, net-of-cost Sharpe loss"),
         "lstm_plus": ({}, True, "ablation: adds ATR, RSI, relative volume, VWAP gap")},
    IM: {"always_long": (dict(rule="always_long"), False, "benchmark: long every final half hour"),
         "sign": (dict(rule="sign"), True, "baseline 1: sign of early return"),
         "reg126": (dict(rule="regression", lookback=126), True, "baseline 2, 126 sessions"),
         "reg252": (dict(rule="regression", lookback=252), True, "baseline 2, 252 sessions"),
         "reg504": (dict(rule="regression", lookback=504), True, "baseline 2, 504 sessions"),
         "reg252_band": (dict(rule="regression", no_trade_band=True), True, "252 sessions, cost band"),
         "sign_longcash": (dict(rule="sign", allow_short=False), True, "labelled long/cash variant"),
         "sign_highvol": (dict(rule="sign", vol_filter=True), True, "extension: high early volatility only"),
         "sign_highvolume": (dict(rule="sign", volume_filter=True), True, "extension: high relative volume only")},
    SA: {"pca_2.0": ({}, True, "PCA/OU, 2.0/0.5/4.0"),
         "pca_AL": (AL, True, "PCA/OU, Avellaneda-Lee 1.25/0.5"),
         "pls_2.0": (dict(factor_model="pls"), True, "PLS/OU, 2.0/0.5/4.0"),
         "pls_AL": (dict(factor_model="pls", **AL), True, "PLS/OU, 1.25/0.5"),
         "pca_2.0_open": (dict(skip_open_minutes=0), True, "PCA/OU including the first 45 minutes"),
         "pca_2.0_flat": (dict(overnight="flatten"), True, "PCA/OU, flat overnight")}}
# diagnostics, never selectable
EXTRA = {SA: {"pca_2.0_nodelay": ("delay0", {}), "pls_2.0_nodelay": ("delay0", dict(factor_model="pls"))}}


def research_fingerprint(cfg) -> str:
    """Everything that can change a backtest: settings, measured spreads and the
    model files. The flags that permit paper orders are left out."""
    c = {k: {x: y for x, y in v.items() if x != "enabled"} if isinstance(v, dict) else v for k, v in cfg.items()}
    f = var_dir(cfg, "data") / "spreads.json"
    models = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(var_dir(cfg, "models", "deep_momentum").glob("*.ckpt"))}
    return fingerprint([c, json.loads(f.read_text())["symbols"] if f.exists() else None, models,
                        (ROOT / "config" / "spinoff_adjustments.csv").read_text()])


class Lab:
    def __init__(self, cfg, log=print):
        self.cfg, self.log, self._p = cfg, log, {}
        self.etfs = set(cfg[DM]["universe"]) | set(cfg[SA]["hedge_etfs"]) | {"BIL"}

    def costs(self, mult=1.0):
        return CostModel(self.cfg, self.etfs, mult)

    def panels(self, sid, symbol=None):
        k = (sid, symbol)
        if k not in self._p:
            self._p[k] = {DM: lambda: deep_momentum_panels(self.cfg), SA: lambda: statarb_panels(self.cfg),
                          IM: lambda: intraday_panels(self.cfg, symbol)}[sid]()
        return self._p[k]

    def strategy(self, sid, name, symbol=None, seeds=None, kind=None, over=None):
        ov = over if over is not None else VARIANTS[sid][name][0]
        cfg = with_overrides(self.cfg, sid, **ov, **({"symbol": symbol} if symbol else {}))
        if sid == DM:
            return DeepMomentum(cfg, name, precompute=self.panels(DM)["daily"], seeds=seeds)
        if sid == IM:
            s = cfg[IM]["symbol"]
            return IntradayMomentum(cfg, self.costs().round_trip(s))
        return StatArb(cfg, statarb_universe(cfg), data_delay_minutes=0 if kind == "delay0" else None)

    def run(self, sid, name, period, mult=1.0, symbol=None, seeds=None, kind=None, over=None, capital=1e6, fail=0.0):
        a, b = self.cfg["periods"][period]
        st = self.strategy(sid, name, symbol, seeds, kind, over)
        res = Backtester(self.cfg, self.panels(sid, symbol), self.costs(mult), capital, fail_rate=fail).run(st, a, b)
        res.model_log = getattr(st, "log", None)
        return res

    def benchmarks(self, period) -> pd.DataFrame:
        a, b = self.cfg["periods"][period]
        from qtp.data.acquire import daily_panel, read_dataset
        df, meta = read_dataset(self.cfg, "daily_yahoo")
        c = frames(daily_panel(df, meta, ["SPY", "BIL"]))["close"].pct_change(fill_method=None)
        return c.loc[a:b].rename(columns={"SPY": "spy", "BIL": "cash"})


def _save(cfg, stage, key, res):
    with open(var_dir(cfg, "results", stage) / f"{key}.pkl", "wb") as f:
        pickle.dump(res, f)


def load_results(cfg, stage) -> dict:
    return {p.stem: pickle.loads(p.read_bytes()) for p in sorted(var_dir(cfg, "results", stage).glob("*.pkl"))}


_LAB = None


def _start(cfg):
    global _LAB
    import torch
    torch.set_num_threads(1)
    _LAB = Lab(cfg)


def _job(stage, period, sid, name, tag, kw):
    _save(_LAB.cfg, stage, f"{sid}__{tag}", _LAB.run(sid, name, period, **kw))
    return f"{sid}__{tag}"


def run_jobs(cfg, stage, period, jobs, log):
    """jobs: (strategy, variant, tag, options). Three processes at most, to limit memory."""
    old = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update(dict.fromkeys(old, "1"))                  # inherited by the workers
    try:
        with ProcessPoolExecutor(min(3, max(1, (os.cpu_count() or 2) // 2)), initializer=_start, initargs=(cfg,)) as ex:
            fs = [ex.submit(_job, stage, period, *j) for j in jobs]
            for n, f in enumerate(as_completed(fs), 1):
                log(f"  {n}/{len(jobs)} {f.result()}")
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


def select(cfg, only=None, log=print) -> pd.DataFrame:
    lab, rows = Lab(cfg, log), []
    spy = lab.benchmarks("development")["spy"]
    todo = [s for s in VARIANTS if not only or s in only]
    for f in var_dir(cfg, "results", "development").glob("*.pkl"):
        if f.stem.split("__")[0] in todo:
            f.unlink()                                          # never mix old and new runs
    jobs = [(s, n, n, {}) for s in todo for n in VARIANTS[s]]
    jobs += [(s, n, n, dict(kind=k, over=ov)) for s in todo for n, (k, ov) in EXTRA.get(s, {}).items()]
    run_jobs(cfg, "development", "development", jobs, log)
    out = load_results(cfg, "development")
    for key, res in out.items():
        sid, name = key.split("__")
        sel = VARIANTS[sid].get(name, (0, False))[1]
        rows.append({"strategy": sid, "variant": name, "selectable": sel, **summary(res, spy)})
    tab = pd.DataFrame(rows)
    tab.to_csv(_reports() / "development.csv", index=False)
    if set(tab["strategy"]) == set(VARIANTS):
        choice = {}
        for sid, g in tab[tab["selectable"]].groupby("strategy"):
            best = g.loc[g["sharpe_net"].idxmax()]
            choice[sid] = {"variant": best["variant"], "overrides": VARIANTS[sid][best["variant"]][0],
                           "development_sharpe_net": float(best["sharpe_net"]),
                           "trial_sharpes": [float(x) for x in g["sharpe_net"]]}
        FROZEN.write_text(json.dumps({"frozen_at": str(pd.Timestamp.now(tz="UTC")), "config": research_fingerprint(cfg),
                                      "rule": "highest net Sharpe on the development period", "choice": choice,
                                      "final_runs": []}, indent=1))
        log("  frozen: " + ", ".join(f"{k} -> {v['variant']}" for k, v in choice.items()))
    return tab


def _reports():
    p = ROOT / "reports"
    p.mkdir(exist_ok=True)
    return p


def final(cfg, log=print) -> dict:
    if not FROZEN.exists():
        raise RuntimeError("no frozen configuration; run: python -m qtp research --stage select")
    fz = json.loads(FROZEN.read_text())
    if fz["config"] != research_fingerprint(cfg):
        raise RuntimeError("settings changed after the freeze; the final test would no longer be untouched")
    fz["final_runs"].append(str(pd.Timestamp.now(tz="UTC")))
    FROZEN.write_text(json.dumps(fz, indent=1))
    lab = Lab(cfg, log)
    spy = lab.benchmarks("final_test")["spy"]
    rows = []

    jobs = []

    def go(sid, name, tag, **kw):
        jobs.append((sid, name, tag, kw))

    def score(sid, name, tag, kw):
        with open(var_dir(cfg, "results", "final") / f"{sid}__{tag}.pkl", "rb") as f:
            res = pickle.load(f)
        m = summary(res, spy)
        m["deflated_sharpe_prob"] = deflated_sharpe(res.daily["net"], fz["choice"][sid]["trial_sharpes"])
        rows.append({"strategy": sid, "variant": tag, "selected": tag == fz["choice"][sid]["variant"], **m})
        log(f"  {sid:22s} {tag:24s} net Sharpe {m['sharpe_net']:+.2f}  gross {m['sharpe_gross']:+.2f}")

    for sid, vs in VARIANTS.items():
        pick = fz["choice"][sid]["variant"]
        for name in vs:
            go(sid, name, name)
        for mult in (0.0, 0.5, 2.0):
            go(sid, pick, f"{pick}@cost{mult:g}x", mult=mult)
        go(sid, pick, f"{pick}@33k", capital=33_333.0)
        go(sid, pick, f"{pick}@fail5pct", fail=0.05)
    for name in ("lstm", "lstm_cost", "lstm_plus"):
        for sd in cfg[DM]["model"]["seeds"]:
            go(DM, name, f"{name}@seed{sd}", seeds=[sd])
    for sym in cfg[IM]["robustness_symbols"]:
        for name in ("sign", "reg252", "always_long"):
            go(IM, name, f"{name}@{sym}", symbol=sym)
    for name, (kind, ov) in EXTRA[SA].items():
        go(SA, name, name, kind=kind, over=ov)
    for f in var_dir(cfg, "results", "final").glob("*.pkl"):
        f.unlink()
    run_jobs(cfg, "final", "final_test", jobs, log)
    for j in jobs:
        score(*j)
    tab = pd.DataFrame(rows)
    tab.to_csv(_reports() / "final_test.csv", index=False)
    return {"table": tab, "frozen": fz}


def intraday_statistics(cfg) -> pd.DataFrame:
    """Predictive-regression evidence by symbol and period (no trading)."""
    from qtp.data.calendar import default_calendar
    from qtp.data.panel import MarketView
    from qtp.strategies.intraday_momentum.signal import oos_r2, ols_nw, rolling_forecast
    rows, lab = [], Lab(cfg)
    for sym in [cfg[IM]["symbol"], *cfg[IM]["robustness_symbols"]]:
        st = lab.strategy(IM, "reg504", symbol=sym)
        st.c = {**st.c, "lookback": 10 ** 6}
        p = lab.panels(IM, sym)
        end = default_calendar().session(
            p["daily"].end[-1].tz_convert("America/New_York").normalize().tz_localize(None))
        t = st._history(MarketView(p, end.close), 0, default_calendar().next_after(end.close)).set_index("date")
        spans = {"all 2016+": (t.index[0], t.index[-1]), "development": cfg["periods"]["development"],
                 "final_test": cfg["periods"]["final_test"]}
        sd = t["vol"].rolling(252, min_periods=60).median().shift(1)
        for L in cfg[IM]["lookback_grid"]:
            t[f"p{L}"], t[f"m{L}"] = (f := rolling_forecast(t, L))["pred"], f["hist_mean"]
        for lab_, (a, b) in spans.items():
            for grp, x in (("all", t.loc[a:b]), ("high early vol", t[t["vol"] >= sd].loc[a:b]),
                           ("low early vol", t[t["vol"] < sd].loc[a:b]), ("ex-dates removed", t[~t["ex_date"]].loc[a:b])):
                f = ols_nw(x["r_early"].to_numpy(), x["r_late"].to_numpy())
                rows.append({"symbol": sym, "period": lab_, "days": grp, "n": f.n, "beta": f.beta, "se_nw": f.se_beta,
                             "t": f.beta / f.se_beta, "ci_lo": f.beta - 1.96 * f.se_beta, "ci_hi": f.beta + 1.96 * f.se_beta,
                             "r2_in": f.r2, **{f"r2_oos_{L}": oos_r2(x["r_late"], x[f"p{L}"], x[f"m{L}"])
                                               for L in cfg[IM]["lookback_grid"]}})
    out = pd.DataFrame(rows)
    out.to_csv(_reports() / "intraday_regressions.csv", index=False)
    return out
