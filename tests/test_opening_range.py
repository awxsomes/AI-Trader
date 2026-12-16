import numpy as np
import pandas as pd
import pytest

from qtp.strategies.opening_range import data as D
from qtp.strategies.opening_range.backtest import daily_returns, trade
from qtp.strategies.opening_range.signal import rank, relative_volume, shares

C = dict(top=2, min_rel_volume=1.0, risk_per_trade=0.01, stop_atr=0.1, max_leverage=4.0, lookback=3)


def day(**kw):
    d = dict(symbol=list("ABCD"), open=[10., 10, 10, 10], high=[11., 12, 11, 11], low=[9., 8, 9, 9],
             close=[10.5, 9, 10, 10.5], atr=[1.] * 4, rel_volume=[2., 5, 9, .9])
    return pd.DataFrame({**d, **kw})


def test_rank_takes_the_busiest_and_skips_dojis_and_quiet_stocks():
    r = rank(day(), C)                      # C is a doji, D has too little volume
    assert list(r["symbol"]) == ["B", "A"]
    assert list(r["side"]) == [-1, 1] and list(r["level"]) == [8, 11]


def test_stop_loss_costs_one_percent_of_a_slot_and_leverage_is_capped():
    assert shares(100_000, 20.0, 5.0, C) * 0.1 * 5.0 == pytest.approx(500)      # 1% of 50,000
    assert shares(100_000, 500.0, 1.0, C) * 500 == pytest.approx(200_000)       # 4 x 50,000


def test_long_runs_to_the_close():
    assert trade([10, 11.2, 12], [10.5, 11.5, 12], [9.9, 11.1, 11.8], [10.4, 11.4, 11.9], 1, 11.2, .5, True) == \
        (1, 11.2, 2, 11.9)


def test_entry_never_fills_better_than_a_gap():
    assert trade([12], [12.5], [11.9], [12.4], 1, 11, .5, True)[1] == 12


def test_ambiguous_minute_gives_both_answers():
    bar = ([10.8], [11.3], [10.2], [11.2])              # low of 10.2 may be before or after the entry at 11
    assert trade(*bar, 1, 11, .5, worst=True)[3] == 10.5
    assert trade(*bar, 1, 11, .5, worst=False)[3] == 11.2


def test_gap_entry_makes_the_stop_certain():
    assert trade([11.5], [11.6], [10.9], [11.6], 1, 11, .5, worst=False)[3] == 11.0


def test_stop_fills_at_a_worse_open():
    assert trade([11, 10], [11.1, 10.1], [10.9, 9.8], [11, 10], 1, 11, .5, False) == (0, 11, 1, 10)


def test_short_mirrors_long():
    i, e, j, x = trade([9.5, 8.9], [9.6, 9.5], [8.9, 8.8], [8.95, 9.4], -1, 9, .4, False)
    assert (i, e, j) == (0, 9, 1) and x == pytest.approx(9.4)


def test_no_breakout_no_trade():
    assert trade([10], [10.5], [9.9], [10], 1, 11, .5, False) is None


def test_relative_volume_uses_only_earlier_sessions():
    s = pd.bdate_range("2024-01-01", periods=5)
    op = pd.DataFrame({"t": s, "symbol": "A", "volume": [1., 2, 3, 4, 100]})
    rv = relative_volume(op, None, 3, s)
    assert rv.iloc[:3].isna().all() and rv.iloc[3] == 2 and rv.iloc[4] == pytest.approx(100 / 3)


def test_features_are_lagged_and_split_free():
    t = pd.bdate_range("2024-01-01", periods=6)
    k = np.array([4, 4, 4, 1, 1, 1.])                   # 4-for-1 split on day 4
    sp = pd.DataFrame({"symbol": "A", "t": t, "open": 25., "high": 26., "low": 24., "close": 25., "volume": 400.})
    raw = sp.assign(**{x: sp[x] * k for x in ("open", "high", "low", "close")}, volume=sp["volume"] / k)
    f = D.features(raw, sp, 2)
    assert f["atr"].iloc[2] == pytest.approx(8) and f["atr"].iloc[4] == pytest.approx(2)
    assert f["avg_volume"].iloc[2] == pytest.approx(100) and f["avg_volume"].iloc[4] == pytest.approx(400)
    sp.loc[5, "high"] = raw.loc[5, "high"] = 99                                     # today's bar must not matter
    assert D.features(raw, sp, 2)["atr"].iloc[5] == f["atr"].iloc[5]


def test_costs_reduce_returns():
    tr = pd.DataFrame(dict(t=[pd.Timestamp("2024-01-02")], side=[1.], level=[100.], atr=[10.], entry=[100.], exit=[101.]))
    s = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    g, n = daily_returns(tr, C, s), daily_returns(tr, C, s, commission=.01, slip_bps=5)
    q = 0.5 * 0.01 / 1.0
    assert g.iloc[0] == pytest.approx(q) and g.iloc[1] == 0
    assert n.iloc[0] == pytest.approx(q * (1 - .02 - 201 * 5e-4))


def test_trades_settle_the_order_of_entry_and_stop():
    from qtp.strategies.opening_range.ticks import stopped_after_entry as f
    assert f([10.2, 11, 11.3], 1, 11, .5) is False      # the low came first
    assert f([10.8, 11, 10.4, 11.2], 1, 11, .5) is True
    assert f([9.6, 9, 9.5], -1, 9, .4) is True
    assert f([10], 1, 11, .5) is None
