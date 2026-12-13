"""Single entry point: python -m qtp <command>."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from qtp.config import ROOT, STRATEGIES, load, var_dir

CONFIRM = "SUBMIT PAPER ORDERS"
ALIAS = {"dm": "deep_momentum", "im": "intraday_momentum", "sa": "statistical_arbitrage"}


def _sids(text: str) -> list[str]:
    if text == "all":
        return list(STRATEGIES)
    out = [ALIAS.get(x.strip(), x.strip()) for x in text.split(",")]
    bad = [x for x in out if x not in STRATEGIES]
    if bad:
        raise SystemExit(f"unknown strategy {bad}; use {', '.join(STRATEGIES)}, dm/im/sa, or all")
    return out


def _etfs(cfg):
    return set(cfg["deep_momentum"]["universe"]) | set(cfg["statistical_arbitrage"]["hedge_etfs"]) | {"BIL"}


def _strategies(cfg, sids, costs):
    """The frozen development choice if there is one, else the configured one."""
    from qtp.backtesting.research import FROZEN
    from qtp.config import with_overrides
    from qtp.data.load import statarb_universe
    from qtp.strategies.deep_momentum.strategy import DeepMomentum
    from qtp.strategies.intraday_momentum.strategy import IntradayMomentum
    from qtp.strategies.statistical_arbitrage.strategy import StatArb
    ch = json.loads(FROZEN.read_text())["choice"] if FROZEN.exists() else {}
    for k in sids:
        cfg = with_overrides(cfg, k, **ch.get(k, {}).get("overrides", {}))
    out = {}
    for k in sids:
        if k == "deep_momentum":
            out[k] = DeepMomentum(cfg, ch.get(k, {}).get("variant", cfg[k]["live_variant"]))
        elif k == "intraday_momentum":
            out[k] = IntradayMomentum(cfg, costs.round_trip(cfg[k]["symbol"]))
        else:
            out[k] = StatArb(cfg, statarb_universe(cfg))
    return cfg, out


def kill_path(cfg):
    return var_dir(cfg, "state") / "KILL"


def cmd_status(cfg, a):
    """Read-only account, clock, asset, position and data checks."""
    from qtp.execution.alpaca_api import PAPER_URL, AlpacaError, DataAPI, LiveTradingRefused, TradingAPI
    from qtp.risk.manager import KillSwitch
    ks = KillSwitch(kill_path(cfg))
    print("kill switch:", "ACTIVE " + ks.reason() if ks.active else "off")
    print("enabled for paper:", [s for s in STRATEGIES if cfg[s]["enabled"]] or "none")
    try:
        t = TradingAPI.from_env()
        acc = t.account()
        ids = "..." + acc["account_number"][-4:]
        print(f"trading ({PAPER_URL}): {acc['status']} account {ids}, equity {float(acc['equity']):,.2f}, "
              f"buying power {float(acc['buying_power']):,.2f}, shorting {acc.get('shorting_enabled')}")
        print("  clock open:", t.clock()["is_open"], "| SPY shortable:", t.asset("SPY").get("shortable"))
        pos, ords = t.positions(), t.orders("open")
        print(f"  existing positions: {len(pos)}, open orders: {len(ords)}")
        if pos or ords:
            print("  these do not belong to this platform's ledgers unless it placed them; "
                  "paper mode will refuse to start on any mismatch")
    except (AlpacaError, LiveTradingRefused) as e:
        print("trading connection NOT working:", e)
    try:
        d = DataAPI.from_env()
        print("market data via", d.source)
        now = pd.Timestamp.now(tz="UTC")
        iso = lambda x: x.strftime("%Y-%m-%dT%H:%M:%SZ")
        for feed in ("sip", "iex"):
            for what, f in (("history (2016)", lambda: len(list(d.bars(["SPY"], "1Day", "2016-01-04T00:00:00Z",
                                                                       "2016-01-12T00:00:00Z", feed)))),
                            ("last 15 minutes", lambda: len(list(d.bars(["SPY"], "1Min", iso(now - pd.Timedelta(minutes=14)),
                                                                        iso(now), feed))) or "allowed, no bars now"),
                            ("latest quote", lambda: d.latest_quotes(["SPY"], feed)["SPY"]["t"])):
                try:
                    print(f"  {feed} {what}: {f()}")
                except AlpacaError as e:
                    print(f"  {feed} {what}: not entitled ({e})")
    except AlpacaError as e:
        print("data connection NOT working:", e)


def cmd_data(cfg, a):
    from qtp.data.acquire import download_all
    download_all(cfg, a.what)


def cmd_train(cfg, a):
    from qtp.data.load import deep_momentum_panels, frames
    from qtp.strategies.deep_momentum.train import train_all
    train_all(cfg, frames(deep_momentum_panels(cfg)["daily"]), a.variants.split(",") if a.variants else None)


def cmd_research(cfg, a):
    from qtp.backtesting import research
    if a.stage == "select":
        research.select(cfg, _sids(a.strategies) if a.strategies != "all" else None)
    elif a.stage == "final":
        research.final(cfg)
    if a.stage in ("stats", "report"):
        research.intraday_statistics(cfg)
    if a.stage == "report":
        from qtp.analytics.report import write_report
        print("wrote", write_report(cfg))


def cmd_backtest(cfg, a):
    """One quick backtest; results are printed, not added to the protocol."""
    from qtp.analytics.metrics import summary
    from qtp.backtesting.research import VARIANTS, Lab
    sid = _sids(a.strategy)[0]
    if a.variant not in VARIANTS[sid]:
        raise SystemExit(f"variants: {', '.join(VARIANTS[sid])}")
    cfg["periods"]["adhoc"] = [a.start, a.end]
    if pd.Timestamp(a.end) >= pd.Timestamp(cfg["periods"]["final_test"][0]):
        print("note: this range includes the final test period; do not use it to choose settings")
    for k, v in summary(Lab(cfg).run(sid, a.variant, "adhoc", mult=a.cost_mult)).items():
        print(f"  {k:18s} {v:.4f}" if isinstance(v, float) else f"  {k:18s} {v}")


def cmd_run(cfg, a):
    from qtp.backtesting.costs import CostModel
    from qtp.data.calendar import default_calendar
    from qtp.execution.alpaca_api import DataAPI, TradingAPI
    from qtp.execution.broker import AlpacaPaperBroker, SimBroker
    from qtp.execution.executor import Executor
    from qtp.execution.feeds import LiveFeed, ReplayFeed
    from qtp.execution.runner import RealClock, Runner, SimClock
    from qtp.risk.manager import KillSwitch, RiskManager
    from qtp.storage.db import Store
    sids = _sids(a.strategies)
    costs = CostModel(cfg, _etfs(cfg))
    paper = a.mode == "paper"
    if paper:
        if a.replay:
            raise SystemExit("replay is a dry-run feature")
        off = [s for s in sids if not cfg[s]["enabled"]]
        if off:
            raise SystemExit(f"not enabled in config/default.yaml: {', '.join(off)}")
        if a.confirm != CONFIRM:
            raise SystemExit(f'paper mode needs: --confirm "{CONFIRM}"')
    cfg, strategies = _strategies(cfg, sids, costs)
    if a.replay:
        ss = default_calendar().between(a.replay, a.replay_end or a.replay)
        if not ss:
            raise SystemExit("no trading session in that range")
        clock = SimClock(ss[0].open - pd.Timedelta(minutes=10))
        name = f"replay_{a.replay}_{a.replay_end or a.replay}"
        (var_dir(cfg, "state") / f"{name}.sqlite").unlink(missing_ok=True)
        store = Store(var_dir(cfg, "state") / f"{name}.sqlite", clock)
        feed = ReplayFeed(cfg, sids, costs, clock)
        broker = SimBroker(store, feed.quotes)
        kill = KillSwitch(var_dir(cfg, "state") / f"{name}.KILL")
        kill.reset()
    else:
        clock, name = RealClock(), a.mode.replace("-", "")
        store = Store(var_dir(cfg, "state") / f"{name}.sqlite", clock)
        uni = strategies["statistical_arbitrage"].stocks if "statistical_arbitrage" in sids else []
        feed = LiveFeed(cfg, sids, DataAPI.from_env(), uni, clock)
        broker = AlpacaPaperBroker(TradingAPI.from_env()) if paper else SimBroker(store, feed.quotes)
        kill = KillSwitch(kill_path(cfg))
    if kill.active:
        print("kill switch is active: only risk reduction will be allowed.", kill.reason())
    ex = Executor(cfg, broker, store, RiskManager(cfg, kill), costs, feed.quotes, feed.adv, clock, clock.sleep)
    ex.start(sids)
    r = Runner(strategies, feed, ex, clock)
    if a.replay:
        for s in ss:
            clock.t = max(clock.t, s.open - pd.Timedelta(minutes=10))
            r.run_session(s)
    else:
        r.run_forever(a.sessions)
    out = var_dir(cfg, "export", name)
    store.export(out)
    print("logs exported to", out)


def cmd_stop(cfg, a):
    """Emergency stop: block new risk, cancel platform orders, optionally flatten."""
    from qtp.backtesting.costs import CostModel
    from qtp.execution.alpaca_api import DataAPI, TradingAPI
    from qtp.execution.broker import AlpacaPaperBroker
    from qtp.execution.executor import Executor
    from qtp.execution.feeds import LiveFeed
    from qtp.execution.runner import RealClock
    from qtp.risk.manager import KillSwitch, RiskManager
    from qtp.storage.db import Store
    from qtp.strategies.base import Decision
    ks = KillSwitch(kill_path(cfg))
    ks.trip("manual stop")                              # first, and needs no network
    print("kill switch ACTIVE; no new risk will be taken")
    db = var_dir(cfg, "state") / "paper.sqlite"
    if not db.exists():
        print("no paper ledger exists, so there is nothing to cancel")
        return
    store, clock = Store(db), RealClock()
    feed = LiveFeed(cfg, [], DataAPI.from_env(), [], clock)
    ex = Executor(cfg, AlpacaPaperBroker(TradingAPI.from_env()), store, RiskManager(cfg, ks),
                  CostModel(cfg, _etfs(cfg)), feed.quotes, clock=clock, sleep=clock.sleep)
    print("cancelled", ex.cancel_platform_orders(), "platform orders")
    if a.flatten:
        ex.start(sorted(store.load_books()))
        now = clock()
        print(ex.execute(f"flatten|{now.isoformat()}", now.date(), {i: Decision([]) for i in ex.books}))
    else:
        print("platform positions were left as they are; add --flatten to close them")


def cmd_reset_kill(cfg, a):
    from qtp.risk.manager import KillSwitch
    KillSwitch(kill_path(cfg)).reset()
    print("kill switch cleared")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m qtp", description=__doc__)
    p.add_argument("--config", help="YAML file merged over config/default.yaml")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("status", help=cmd_status.__doc__).set_defaults(f=cmd_status)
    q = sp.add_parser("data", help="download research data")
    q.add_argument("--what", choices=["all", "daily", "intraday", "statarb", "spreads"], default="all")
    q.set_defaults(f=cmd_data)
    q = sp.add_parser("train", help="train the deep momentum models")
    q.add_argument("--variants", help="comma list of lstm,lstm_cost,lstm_plus")
    q.set_defaults(f=cmd_train)
    q = sp.add_parser("research", help="variant selection, final test, report")
    q.add_argument("--stage", choices=["select", "final", "stats", "report"], required=True)
    q.add_argument("--strategies", default="all")
    q.set_defaults(f=cmd_research)
    q = sp.add_parser("backtest", help=cmd_backtest.__doc__)
    q.add_argument("--strategy", required=True)
    q.add_argument("--variant", required=True)
    q.add_argument("--start", default="2019-07-01")
    q.add_argument("--end", default="2023-12-31")
    q.add_argument("--cost-mult", type=float, default=1.0)
    q.set_defaults(f=cmd_backtest)
    q = sp.add_parser("run", help="dry-run (default) or paper session loop")
    q.add_argument("--mode", choices=["dry-run", "paper"], default="dry-run")
    q.add_argument("--strategies", default="all")
    q.add_argument("--sessions", type=int, help="stop after this many sessions")
    q.add_argument("--replay", metavar="YYYY-MM-DD", help="dry-run a past session from cached data")
    q.add_argument("--replay-end", metavar="YYYY-MM-DD")
    q.add_argument("--confirm", default="")
    q.set_defaults(f=cmd_run)
    q = sp.add_parser("stop", help=cmd_stop.__doc__)
    q.add_argument("--flatten", action="store_true", help="also close platform-managed positions")
    q.set_defaults(f=cmd_stop)
    sp.add_parser("reset-kill", help="clear the kill switch").set_defaults(f=cmd_reset_kill)
    a = p.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")                          # never overrides existing variables
    from qtp.execution.alpaca_api import AlpacaError, LiveTradingRefused
    from qtp.execution.executor import Blocked
    try:
        a.f(load(a.config), a)
    except (AlpacaError, LiveTradingRefused, Blocked, FileNotFoundError, RuntimeError) as e:
        print(f"ERROR ({type(e).__name__}): {e}", file=sys.stderr)
        return 1
    return 0
