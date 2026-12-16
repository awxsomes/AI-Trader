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


SHORT = {**{v: k for k, v in ALIAS.items()}, "opening_range": "orb"}


def kill_path(cfg, sid=None, mode="paper"):
    """Without a strategy: the file that stops all of them."""
    name = "KILL" if sid is None else f"KILL_{SHORT[sid]}" + ("" if mode == "paper" else "_dryrun")
    return var_dir(cfg, "state") / name


def own_account(cfg, sid):
    """Each strategy trades its own account with all of its capital. The order
    limit scales with capital exactly as in the backtests; the gross limit of
    1.0 still applies."""
    r = cfg["risk"]
    return {**cfg, "allocation": {**cfg["allocation"], sid: 1.0},
            "risk": {**r, "max_order_notional": max(r["max_order_notional"], 2 * r["capital_cap"])}}


def cmd_status(cfg, a):
    """Read-only account, clock, asset, position and data checks."""
    from qtp.execution.alpaca_api import PAPER_URL, AlpacaError, DataAPI, LiveTradingRefused, TradingAPI
    from qtp.risk.manager import KillSwitch
    for sid in (None, *STRATEGIES, "opening_range"):
        ks = KillSwitch(kill_path(cfg, sid))
        if ks.active:
            print(f"kill switch ACTIVE for {sid or 'all strategies'}: {ks.reason()}")
    if not any(kill_path(cfg, x).exists() for x in (None, *STRATEGIES, "opening_range")):
        print("kill switches: off")
    print("enabled for paper:", [s for s in STRATEGIES if cfg[s]["enabled"]] or "none")
    print(f"trading accounts ({PAPER_URL}):")
    ids = {}
    for sid in (*STRATEGIES, "opening_range"):
        try:
            t = TradingAPI.from_env(sid)
            acc = t.account()
            pos, ords = t.positions(), t.orders("open")
            print(f"  {sid}: {acc['status']} ...{acc['account_number'][-4:]}, equity {float(acc['equity']):,.2f}, "
                  f"positions {len(pos)}, open orders {len(ords)}, shorting {acc.get('shorting_enabled')}")
            if acc["account_number"] in ids:
                print(f"    PROBLEM: the same account as {ids[acc['account_number']]}")
            ids[acc["account_number"]] = sid
            if (pos or ords) and not (var_dir(cfg, "state") / f"paper_{SHORT[sid]}.sqlite").exists():
                print("    these were not opened by this platform; paper mode will refuse to start")
        except (AlpacaError, LiveTradingRefused) as e:
            print(f"  {sid}: NOT working: {e}")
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
    if len(sids) > 1 and not a.replay:
        raise SystemExit("each strategy has its own account and runs in its own process; start them one at a time "
                         "(--strategies dm, im or sa) or use scripts/schedule.ps1")
    from qtp.execution.awake import keep_awake
    with keep_awake():
        for sid in sids:
            _run_one(cfg, sid, a, costs, paper)


def _run_one(cfg, sid, a, costs, paper):
    from qtp.data.calendar import default_calendar
    from qtp.execution.alpaca_api import DataAPI, TradingAPI
    from qtp.execution.broker import AlpacaPaperBroker, SimBroker
    from qtp.execution.executor import Executor
    from qtp.execution.feeds import LiveFeed, ReplayFeed
    from qtp.execution.runner import RealClock, Runner, SimClock
    from qtp.risk.manager import KillSwitch, RiskManager
    from qtp.storage.db import Store
    cfg, strategies = _strategies(own_account(cfg, sid), [sid], costs)
    state, capital = var_dir(cfg, "state"), cfg["risk"]["capital_cap"]
    if a.replay:
        ss = default_calendar().between(a.replay, a.replay_end or a.replay)
        if not ss:
            raise SystemExit("no trading session in that range")
        clock = SimClock(ss[0].open - pd.Timedelta(minutes=10))
        name = f"replay_{SHORT[sid]}_{a.replay}_{a.replay_end or a.replay}"
        (state / f"{name}.sqlite").unlink(missing_ok=True)
        store = Store(state / f"{name}.sqlite", clock)
        feed = ReplayFeed(cfg, [sid], costs, clock)
        broker = SimBroker(store, feed.quotes, capital)
        kill = KillSwitch(state / f"{name}.KILL")
        kill.reset()
    else:
        clock, name = RealClock(), f"{a.mode.replace('-', '')}_{SHORT[sid]}"
        store = Store(state / f"{name}.sqlite", clock)
        uni = strategies[sid].stocks if sid == "statistical_arbitrage" else []
        feed = LiveFeed(cfg, [sid], DataAPI.from_env(sid), uni, clock)
        broker = AlpacaPaperBroker(TradingAPI.from_env(sid)) if paper else SimBroker(store, feed.quotes, capital)
        kill = KillSwitch(kill_path(cfg, sid, a.mode), kill_path(cfg))
    if kill.active:
        print("kill switch is active: only risk reduction will be allowed.", kill.reason())
    ex = Executor(cfg, broker, store, RiskManager(cfg, kill), costs, feed.quotes, feed.adv, clock, clock.sleep)
    ex.start([sid])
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


def _orb(cfg, paper: bool, data=True):
    """Settings, session parts and clock of the opening range breakout."""
    import yaml
    from qtp.execution.alpaca_api import DataAPI, TradingAPI
    from qtp.execution.runner import RealClock
    from qtp.risk.manager import KillSwitch
    from qtp.storage.db import Store
    sid, mode, clock = "opening_range", "paper" if paper else "dry-run", RealClock()
    c = yaml.safe_load((ROOT / "config" / "opening_range.yaml").read_text(encoding="utf-8"))
    return dict(c=c, data=DataAPI.from_env(sid) if data else None, trading=TradingAPI.from_env(sid),
                store=Store(var_dir(cfg, "state") / f"{mode.replace('-', '')}_orb.sqlite", clock),
                kill=KillSwitch(kill_path(cfg, sid, mode), kill_path(cfg)), clock=clock, paper=paper)


def cmd_orb(cfg, a):
    """Opening range breakout on stocks in play: dry-run (default) or paper."""
    from qtp.execution.awake import keep_awake
    from qtp.strategies.opening_range.live import run
    paper = a.mode == "paper"
    if paper and a.confirm != CONFIRM:
        raise SystemExit(f'paper mode needs: --confirm "{CONFIRM}"')
    x = _orb(cfg, paper)
    with keep_awake():
        run(**x, sessions=a.sessions)
    out = var_dir(cfg, "export", f"{'paper' if paper else 'dryrun'}_orb")
    x["store"].export(out)
    print("logs exported to", out)


def _stop_orb(cfg, flatten):
    from qtp.data.calendar import default_calendar
    from qtp.strategies.opening_range.live import Session
    if not (var_dir(cfg, "state") / "paper_orb.sqlite").exists():
        print("opening_range: no paper ledger exists, so there is nothing to cancel")
        return
    x = Session(**_orb(cfg, True, data=False))
    x.cancel_entries()
    print("opening_range: unfilled entries cancelled; stop losses of open positions stay in force")
    if flatten:
        now = x.clock()
        s = default_calendar().next_after(now)
        if now < s.open:
            raise RuntimeError("the market is closed; positions cannot be closed now")
        print("opening_range: flat" if x.flatten(s, now + pd.Timedelta(minutes=1)) else "opening_range: NOT FLAT")


def cmd_stop(cfg, a):
    """Emergency stop: block new risk, cancel platform orders, optionally flatten."""
    from qtp.risk.manager import KillSwitch
    names = [x.strip() for x in a.strategies.split(",")]
    orb = a.strategies == "all" or "orb" in names
    rest = ",".join(x for x in names if x != "orb")
    sids = _sids(rest) if rest else []
    for p in [kill_path(cfg)] if a.strategies == "all" else [
            kill_path(cfg, s) for s in (*sids, *(["opening_range"] if orb else []))]:
        KillSwitch(p).trip("manual stop")               # first, and needs no network
    print(f"kill switch ACTIVE for {', '.join([*sids, *(['opening_range'] if orb else [])])}; no new risk will be taken")
    failed = []
    for sid in (*sids, *(["opening_range"] if orb else [])):    # one account failing must not stop the others
        try:
            _stop_orb(cfg, a.flatten) if sid == "opening_range" else _stop_one(cfg, sid, a.flatten)
        except Exception as e:
            failed.append(sid)
            print(f"{sid}: FAILED ({type(e).__name__}: {e}); check this account by hand", file=sys.stderr)
    if failed:
        raise RuntimeError(f"stop did not complete for {', '.join(failed)}")


def _stop_one(cfg, sid, flatten):
    from qtp.backtesting.costs import CostModel
    from qtp.execution.alpaca_api import DataAPI, TradingAPI
    from qtp.execution.broker import AlpacaPaperBroker
    from qtp.execution.executor import Executor
    from qtp.execution.feeds import LiveFeed
    from qtp.execution.runner import RealClock
    from qtp.risk.manager import KillSwitch, RiskManager
    from qtp.storage.db import Store
    from qtp.strategies.base import Decision
    db = var_dir(cfg, "state") / f"paper_{SHORT[sid]}.sqlite"
    if not db.exists():
        print(f"{sid}: no paper ledger exists, so there is nothing to cancel")
        return
    cfg, store, clock = own_account(cfg, sid), Store(db), RealClock()
    feed = LiveFeed(cfg, [], DataAPI.from_env(sid), [], clock)
    ex = Executor(cfg, AlpacaPaperBroker(TradingAPI.from_env(sid)), store,
                  RiskManager(cfg, KillSwitch(kill_path(cfg, sid), kill_path(cfg))),
                  CostModel(cfg, _etfs(cfg)), feed.quotes, clock=clock, sleep=clock.sleep)
    print(f"{sid}: cancelled {ex.cancel_platform_orders()} platform orders")
    if flatten:
        ex.start([sid])
        now = clock()
        print(f"{sid}:", ex.execute(f"flatten|{now.isoformat()}", now.date(), {i: Decision([]) for i in ex.books}))
    else:
        print(f"{sid}: platform positions were left as they are; add --flatten to close them")


def cmd_reset_kill(cfg, a):
    from qtp.risk.manager import KillSwitch
    for sid in (None, *STRATEGIES, "opening_range"):
        for mode in ("paper", "dry-run"):
            KillSwitch(kill_path(cfg, sid, mode)).reset()
    print("kill switches cleared")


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
    q = sp.add_parser("orb", help=cmd_orb.__doc__)
    q.add_argument("--mode", choices=["dry-run", "paper"], default="dry-run")
    q.add_argument("--sessions", type=int, help="stop after this many sessions")
    q.add_argument("--confirm", default="")
    q.set_defaults(f=cmd_orb)
    q = sp.add_parser("stop", help=cmd_stop.__doc__)
    q.add_argument("--strategies", default="all", help="all, or a comma list of dm, im, sa, orb")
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
