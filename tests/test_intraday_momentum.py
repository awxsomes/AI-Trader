import numpy as np
import pandas as pd
import pytest
from conftest import minute_panels

from qtp.backtesting.costs import CostModel
from qtp.backtesting.engine import Backtester
from qtp.data.calendar import NY, default_calendar
from qtp.data.load import adjustment_panel
from qtp.data.panel import MarketView
from qtp.strategies.base import BookState
from qtp.strategies.intraday_momentum.signal import early_features, late_return, ols_nw, oos_r2, rolling_forecast
from qtp.strategies.intraday_momentum.strategy import IntradayMomentum

CAL = default_calendar()
M = lambda k: pd.Timedelta(minutes=k)


def strat(cfg, **kw):
    cfg["intraday_momentum"].update({"lookback": 30, **kw})
    return IntradayMomentum(cfg, 1.5e-4)


def test_calendar_dst_holidays_and_early_close():
    # the UTC open moves with daylight saving while New York time does not
    assert CAL.session("2024-03-08").open.hour == 14 and CAL.session("2024-03-11").open.hour == 13
    for d in ("2024-03-08", "2024-03-11", "2024-11-04"):
        assert CAL.session(d).open.tz_convert(NY).strftime("%H:%M") == "09:30"
    assert CAL.session("2024-12-25") is None and CAL.session("2024-07-06") is None
    assert CAL.session("2024-11-29").early_close and not CAL.session("2024-11-27").early_close
    assert CAL.previous("2024-01-16").date == pd.Timestamp("2024-01-12")      # long weekend


def test_return_math_and_prior_close_alignment():
    p, truth = minute_panels(noise=0)
    v = MarketView(p)
    for d in ("2024-01-16", "2024-02-20", "2024-03-11"):                       # after a holiday; after DST
        s = CAL.session(d)
        v.now = s.close
        e = early_features(v, 0, s, CAL.previous(d))
        assert e.r_early == pytest.approx(truth.loc[d, "early"], abs=1e-9)
        assert late_return(v, 0, s) == pytest.approx(truth.loc[d, "late"], abs=1e-9)


def test_signal_cannot_see_the_future():
    p, _ = minute_panels()
    s = CAL.session("2024-04-02")
    with pytest.raises(ValueError):
        early_features(MarketView(p, s.open + M(29)), 0, s, CAL.previous(s.date))
    with pytest.raises(ValueError):
        late_return(MarketView(p, s.close - M(1)), 0, s)


def test_decision_ignores_anything_after_the_decision_time(cfg):
    out = []
    for corrupt in (False, True):
        p, _ = minute_panels()
        s = CAL.session("2024-04-02")
        now = s.close - M(30)
        if corrupt:
            k = p["min1"].rows_available(now)
            p["min1"].fields["close"][k:] *= 3
            p["daily"].fields["close"][p["daily"].rows_available(now):] *= 3
        out.append(strat(cfg).decide(MarketView(p, now), now, s, BookState(1e5, {})))
    a, b = out
    assert a.signals[0].target_weight == b.signals[0].target_weight and a.diagnostics == b.diagnostics
    assert a.signals[0].event_time <= a.signals[0].decision_time


def test_missing_prior_session_or_incomplete_open_gives_no_trade(cfg):
    p, _ = minute_panels()
    s = CAL.session("2024-04-02")
    now = s.close - M(30)
    mn = p["min1"]
    k = mn.first_start_at_or_after(s.open)
    mn.fields["close"][k + 5:k + 25] = np.nan                                 # 20 of 30 bars missing
    assert strat(cfg).decide(MarketView(p, now), now, s, BookState(1e5, {})).signals == []
    p, _ = minute_panels()
    d = p["daily"]
    j = d.rows_available(now) - 1
    keep = np.arange(len(d.end)) != j                                         # yesterday's close never arrived
    from qtp.data.panel import Panel
    p["daily"] = Panel(d.start[keep], d.end[keep], d.symbols, {f: x[keep] for f, x in d.fields.items()})
    assert strat(cfg).decide(MarketView(p, now), now, s, BookState(1e5, {})).signals == []


def test_delayed_ten_oclock_price_is_rejected():
    p, _ = minute_panels()
    s = CAL.session("2024-04-02")
    k = p["min1"].first_start_at_or_after(s.open)
    p["min1"].fields["close"][k + 22:k + 30] = np.nan                         # nothing in the last 8 minutes
    assert early_features(MarketView(p, s.close), 0, s, CAL.previous(s.date)) is None


def test_regression_recovers_beta_and_never_uses_the_current_row(cfg):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 800)
    t = pd.DataFrame({"r_early": x, "r_late": 0.1 * x + rng.normal(0, 0.001, 800)})
    f = ols_nw(t["r_early"].to_numpy(), t["r_late"].to_numpy())
    assert abs(f.beta - 0.1) < 3 * f.se_beta
    a = rolling_forecast(t, 100)
    t2 = t.copy()
    t2.loc[500:, "r_late"] = 9.0
    b = rolling_forecast(t2, 100)
    assert a.loc[500, "pred"] == b.loc[500, "pred"] and a.loc[501, "pred"] != b.loc[501, "pred"]
    assert oos_r2(t["r_late"], a["pred"], a["hist_mean"]) > 0.3


def test_split_and_dividend_adjustment():
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    row = lambda c: pd.DataFrame({"symbol": "X", "t": days, "open": c, "high": c, "low": c, "close": c, "volume": 1.0})
    raw = row([100.0, 100.0, 50.0, 49.5])                 # 2:1 split on the 4th, 1% dividend on the 5th
    adj = row([49.5, 49.5, 49.5, 49.5])
    f = adjustment_panel(raw, adj, {"symbols": ["X"]}, ["X"]).fields["next_factor"][:, 0]
    np.testing.assert_allclose(f, [1, 0.5, 0.99, 1])


def test_schedule_window_early_close_and_dst(cfg):
    st = strat(cfg)
    assert st.schedule(CAL.session("2024-11-29")) == []                       # early close: skipped by default
    for d in ("2024-03-08", "2024-03-11"):
        a, b = (t.tz_convert(NY).strftime("%H:%M") for t in st.schedule(CAL.session(d)))
        assert (a, b) == ("15:30", "15:58")
    a, b = (t.tz_convert(NY).strftime("%H:%M") for t in strat(cfg, trade_early_closes=True).schedule(CAL.session("2024-11-29")))
    assert (a, b) == ("12:30", "12:58")


def test_never_decides_outside_window(cfg):
    p, _ = minute_panels()
    s = CAL.session("2024-04-02")
    for k in (0, 45, 200, 359, 366, 380):
        now = s.open + M(k)
        assert strat(cfg).decide(MarketView(p, now), now, s, BookState(1e5, {})) is None
    assert strat(cfg).decide(MarketView(p, s.close - M(2)), s.close - M(2), s, BookState(1e5, {"SPY": 5})).signals == []


def test_backtest_is_flat_overnight_and_trades_only_in_window(cfg):
    p, _ = minute_panels(n=120, beta=0.5)
    r = Backtester(cfg, p, CostModel(cfg, {"SPY"})).run(strat(cfg), "2024-03-01", "2024-06-14")
    t = pd.DatetimeIndex(r.fills["fill_time"]).tz_convert(NY)
    hm = t.hour * 60 + t.minute
    assert len(r.fills) > 50 and ((hm >= 930) & (hm < 960)).all()
    assert r.fills.groupby("session")["qty"].sum().abs().max() < 1e-9
    assert r.daily["net"].mean() > 0 and (r.risk_events["rule"] == "forced_liquidation").sum() == 0


def test_failed_liquidation_is_forced_and_reported(cfg):
    p, _ = minute_panels(n=60)
    m = p["min1"]
    s = CAL.session("2024-03-15")
    k = m.first_start_at_or_after(s.close - M(3))
    m.fields["open"][k:k + 3] = np.nan                                        # no executable price at the exit
    r = Backtester(cfg, p, CostModel(cfg, {"SPY"})).run(strat(cfg, rule="always_long"), "2024-03-15", "2024-03-18")
    assert set(r.risk_events["rule"]) >= {"failed_fill", "forced_liquidation"}
    assert r.daily.loc["2024-03-15", "net_exposure"] == 0


def test_rules_band_and_long_cash(cfg):
    p, truth = minute_panels(beta=-0.5)
    neg = [d for d in truth.index[40:] if truth.loc[d, "early"] < -0.002][0]
    s = CAL.session(neg)
    now = s.close - M(30)
    go = lambda **k: strat(cfg, **{**dict(rule="sign", allow_short=True, no_trade_band=False), **k}).decide(
        MarketView(p, now), now, s, BookState(1e5, {}))
    assert go().signals[0].target_weight < 0
    assert go(rule="regression").signals[0].target_weight > 0                 # learned reversal
    assert go(allow_short=False).diagnostics["skip"] == "long/cash variant"
    st = strat(cfg, rule="regression", no_trade_band=True, allow_short=True)
    st.round_trip = 1.0
    assert st.decide(MarketView(p, now), now, s, BookState(1e5, {})).diagnostics["skip"] == "inside cost band"
