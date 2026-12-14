import pytest

from qtp import cli
from qtp.config import STRATEGIES, load
from qtp.risk.manager import KillSwitch, RiskManager


@pytest.fixture
def cfg(tmp_path):
    return load(overrides={"paths": {"var": str(tmp_path)}})


def test_one_strategy_stop_leaves_the_others_running_and_a_global_stop_does_not(cfg):
    ks = {s: KillSwitch(cli.kill_path(cfg, s), cli.kill_path(cfg)) for s in STRATEGIES}
    ks["deep_momentum"].trip("drawdown")
    assert [ks[s].active for s in STRATEGIES] == [True, False, False]
    KillSwitch(cli.kill_path(cfg)).trip("manual stop")
    assert all(k.active for k in ks.values())
    dry = KillSwitch(cli.kill_path(cfg, "deep_momentum", "dry-run"))
    assert not dry.active                                   # a dry-run and paper do not share their own switch


def test_own_account_uses_all_capital_and_can_trade_full_size_after_gains(cfg):
    c = cli.own_account(cfg, "intraday_momentum")
    assert c["allocation"]["intraday_momentum"] == 1.0 and cfg["allocation"]["intraday_momentum"] < 0.34
    g = RiskManager(c).gate("intraday_momentum", 110_000.0, {}, {"SPY": 1100.0}, {"SPY": 100.0})
    assert g.targets == {"SPY": 1100.0} and not g.events


def test_live_modes_refuse_several_strategies_in_one_process(capsys):
    with pytest.raises(SystemExit, match="own account"):
        cli.main(["run", "--strategies", "all"])


def test_stop_without_ledgers_still_trips_the_switch(cfg, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load", lambda p=None: cfg)
    assert cli.main(["stop", "--strategies", "im"]) == 0
    assert cli.kill_path(cfg, "intraday_momentum").exists() and not cli.kill_path(cfg).exists()
    assert cli.main(["stop"]) == 0 and cli.kill_path(cfg).exists()
    assert cli.main(["reset-kill"]) == 0 and not cli.kill_path(cfg).exists()
