import json

import numpy as np
import pandas as pd
import pytest

from qtp.analytics.metrics import max_drawdown, sharpe
from qtp.analytics.report import combine, live_stop, over_cash
from qtp.backtesting import research
from qtp.config import load


@pytest.fixture
def cfg(tmp_path):
    return load(overrides={"paths": {"var": str(tmp_path)}})


def test_enabling_a_strategy_keeps_the_freeze_but_settings_and_spreads_break_it(cfg, tmp_path):
    a = research.research_fingerprint(cfg)
    cfg["intraday_momentum"]["enabled"] = True
    assert research.research_fingerprint(cfg) == a
    cfg["intraday_momentum"]["lookback"] += 1
    b = research.research_fingerprint(cfg)
    assert b != a
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "spreads.json").write_text(json.dumps({"symbols": {"SPY": {"half_spread_bps": 1}}}))
    assert research.research_fingerprint(cfg) != b


def test_final_test_is_refused_without_or_after_a_broken_freeze(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(research, "FROZEN", tmp_path / "frozen.json")
    with pytest.raises(RuntimeError, match="no frozen"):
        research.final(cfg)
    (tmp_path / "frozen.json").write_text(json.dumps({"config": "something else", "final_runs": []}))
    with pytest.raises(RuntimeError, match="settings changed"):
        research.final(cfg)


def test_combined_book_and_live_stop():
    ix = pd.date_range("2024-01-01", periods=3)
    f = lambda r: pd.DataFrame({"net": r, "gross": r, "equity": 100 * np.cumprod(1 + np.array(r))}, index=ix)
    c = combine({"a": f([0.1, 0.0, 0.0]), "b": f([-0.1, 0.0, 0.1])})["net"]
    assert np.isclose(c.iloc[0], 0) and np.isclose((1 + c).prod(), (1.1 + 0.9 * 1.1) / 2)
    assert live_stop(f([0.0, -0.1, -0.15]), 0.2) == "2024-01-03" and live_stop(f([0.1, 0.0, 0.0]), 0.2) == "never"
    assert np.isclose(max_drawdown([-0.5, 1.0]), -0.5) and np.isnan(sharpe([0.0, 0.0]))


def test_cash_yield_is_charged_only_on_overnight_net_exposure():
    ix = pd.date_range("2024-01-01", periods=3)
    d = pd.DataFrame({"net": [0.0, 0.01, 0.0], "net_exposure": [1.0, 0.0, 0.5]}, index=ix)
    assert np.allclose(over_cash(d, pd.Series(0.001, ix)), [0.0, 0.009, 0.0])
