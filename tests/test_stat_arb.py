import numpy as np
import pandas as pd
import pytest
from conftest import bar15_panel
from sklearn.cross_decomposition import PLSRegression

from qtp.backtesting.costs import CostModel
from qtp.backtesting.engine import Backtester
from qtp.data.calendar import NY, default_calendar
from qtp.data.panel import MarketView
from qtp.strategies.base import BookState
from qtp.strategies.statistical_arbitrage import extensions as X
from qtp.strategies.statistical_arbitrage import factors, ou
from qtp.strategies.statistical_arbitrage.strategy import StatArb

STOCKS = [f"S{i:02d}" for i in range(30)]
ETFS = ["SPY", "XLK", "XLE"]
CAL = default_calendar()


def factor_data(T=2000, n=30, p=3, seed=0, noise=3e-4):
    rng = np.random.default_rng(seed)
    F, L = rng.normal(0, [0.003, 0.002, 0.0015], (T, p)), rng.normal(1, 0.7, (n, p))
    return F @ L.T + rng.normal(0, noise, (T, n)), F, L


def test_pca_recovers_factor_space_and_residual_identity():
    R, F, L = factor_data()
    m, _ = factors.fit("pca", R, F, 3, 9)
    assert m.explained.sum() > 0.95 and m.r2.min() > 0.8 and m.hedge_r2.min() > 0.99
    e = m.residuals(R)
    assert abs(e.mean()) < 1e-12                                          # actual minus predicted, with intercept
    np.testing.assert_allclose(e, R - (m.alpha + R @ m.B.T))
    assert np.abs(np.corrcoef(np.hstack([e, F]).T)[:30, 30:]).max() < 0.2


def test_eigenvector_sign_order_and_subspace_tracking():
    V = np.linalg.qr(np.random.default_rng(0).normal(size=(20, 4)))[0]
    W, cos = factors.align(-V[:, [1, 0, 3, 2]], V)
    np.testing.assert_allclose(W, V, atol=1e-12)
    np.testing.assert_allclose(cos, 1)
    assert factors.subspace_overlap(V, -V[:, ::-1]) == pytest.approx(1)


@pytest.mark.parametrize("comps", [1, 3, 9])
def test_pls_matches_sklearn_and_excludes_target(comps):
    R, _, _ = factor_data(T=600, n=14, noise=1e-3)
    Z = (R - R.mean(0)) / R.std(0)
    C = factors.pls1_all(Z, comps)
    assert np.all(np.diag(C) == 0)
    for i in (0, 7):
        o = [k for k in range(14) if k != i]
        want = PLSRegression(comps, scale=False).fit(Z[:, o], Z[:, i]).coef_.ravel()
        np.testing.assert_allclose(C[o, i], want, atol=1e-6)


def test_pls_prediction_of_a_stock_ignores_its_own_return():
    R, F, _ = factor_data()
    m, _ = factors.fit("pls", R, F, 3, 9)
    R2 = R[-5:].copy()
    R2[:, 4] += 0.05
    d = m.residuals(R2) - m.residuals(R[-5:])
    np.testing.assert_allclose(d[:, 4], 0.05)                             # moves one for one: sign and exclusion


def test_ou_parameter_recovery_and_formulas():
    rng = np.random.default_rng(1)
    k, mu, s, dt = 8.0, 0.3, 0.5, 1 / 252
    x = ou.simulate(k, mu, s, dt, 60_000, rng=rng)
    for o in (ou.fit_ols(x, dt), ou.fit_mle(x, dt)):
        assert o.kappa[0] == pytest.approx(k, rel=0.1) and o.mu[0] == pytest.approx(mu, abs=0.02)
        assert o.sigma[0] == pytest.approx(s, rel=0.02)
        assert o.sd_eq[0] == pytest.approx(o.sigma[0] / np.sqrt(2 * o.kappa[0]))
        assert o.half_life[0] == pytest.approx(np.log(2) / o.kappa[0])
        assert x.std() == pytest.approx(o.sd_eq[0], rel=0.1)


def test_nonstationary_series_are_rejected():
    rng = np.random.default_rng(0)
    walks = np.cumsum(rng.normal(size=(460, 400)), 0)
    o = ou.fit_ols(walks)
    accepted = o.valid & (o.tstat <= -2.86) & (o.half_life <= 69)
    assert accepted.mean() < 0.08                                         # nominal 5% test size
    good = np.column_stack([ou.simulate(0.05, 0, 1, 1, 460, rng=rng) for _ in range(100)])
    g = ou.fit_ols(good)
    assert (g.valid & (g.tstat <= -2.86)).mean() > 0.9
    e = ou.fit_ols(np.exp(0.02 * np.arange(300)))                         # explosive: a > 1
    assert not e.valid[0] and np.isnan(e.sd_eq[0])


def test_kalman_em_beats_mle_under_observation_noise():
    rng = np.random.default_rng(3)
    x = ou.simulate(0.05, 0.0, 0.3, 1, 4000, rng=rng)
    y = x + rng.normal(0, 0.5, len(x))
    em, ml = X.fit_em(y), ou.fit_mle(y)
    assert np.all(np.diff(em["loglik"]) > -1e-6)                          # EM never lowers the likelihood
    assert abs(em["ou"].kappa[0] - 0.05) < abs(ml.kappa[0] - 0.05) / 3
    assert em["obs_var"] == pytest.approx(0.25, rel=0.15)
    assert ((em["state"] - x) ** 2).mean() < ((y - x) ** 2).mean()


def test_optimal_control_formula():
    for g in (-0.5, -4.0):
        nu = 1 / np.sqrt(1 - g)
        assert X.D(0, g) == pytest.approx(nu ** 2) and X.D(50, g) == pytest.approx(nu)
        t, h = 0.7, 1e-5
        assert (X.D(t + h, g) - X.D(t - h, g)) / (2 * h) == pytest.approx(nu ** 2 - X.D(t, g) ** 2, rel=1e-5)
        C = lambda s: np.cosh(nu * s) + nu * np.sinh(nu * s)              # the printed C' really is dC/dt
        assert (C(t + h) - C(t - h)) / (2 * h) == pytest.approx(nu * np.sinh(nu * t) + nu ** 2 * np.cosh(nu * t), rel=1e-6)
    with pytest.raises(ValueError):
        X.D(1, 0.5)
    f = X.optimal_fraction(0.02, 0.05, 0.0, 0.003, 100, -4.0)
    assert f < 0 and X.optimal_fraction(-0.02, 0.05, 0.0, 0.003, 100, -4.0) == pytest.approx(-f)
    assert X.optimal_fraction(0.02, 0.05, 0.0, 0.003, 100, -4.0, 1.0) == -1.0
    # scaling X and sigma together leaves the wealth at risk unchanged
    assert X.optimal_fraction(0.2, 0.05, 0.0, 0.03, 100, -4.0) * 0.2 == pytest.approx(f * 0.02)


def test_optimal_control_maximises_expected_utility():
    g, T, n, N = -4.0, 3.0, 600, 20_000
    dt, rng = T / n, np.random.default_rng(0)
    x, w = np.zeros(N), np.ones((3, N))
    for k in range(n):
        dx = -x * dt + rng.normal(size=N) * np.sqrt(dt)
        for j, m in enumerate((0.5, 1.0, 1.8)):
            w[j] *= np.maximum(1 - m * x * X.D(T - k * dt, g) * dx, 1e-9)
        x = x + dx
    ce = (w ** g).mean(1) ** (1 / g)
    assert ce[1] > ce[0] and ce[1] > ce[2]


@pytest.fixture
def setup(cfg):
    c = cfg["statistical_arbitrage"]
    c.update(hedge_etfs=ETFS, n_factors=3, pls_components=3, window_days=25, ou_window_days=15, entry=1.5,
             max_half_life_days=5.0)
    p, _ = bar15_panel(STOCKS, ETFS, days=60)
    return cfg, p


def at(st, p, d, k=15):
    s = CAL.session(d)
    now = st.schedule(s)[k]
    return s, now, MarketView({"min15": p}, now - st.data_delay)


@pytest.mark.parametrize("kind", ["pca", "pls"])
def test_decision_direction_hedge_and_neutrality(setup, kind):
    cfg, p = setup
    cfg["statistical_arbitrage"]["factor_model"] = kind
    st = StatArb(cfg, STOCKS)
    s, now, v = at(st, p, "2023-03-15", 10)
    d = st.decide(v, now, s, BookState(1e6, {}))
    assert d.atomic and st.packages
    z, px, net = st.scores(), v.last_price("min15"), 0.0
    for name, pk in st.packages.items():
        k = st.m["ix"][name]
        assert np.sign(pk["qty"]) == -np.sign(z[k])                       # rich (positive) residual is sold
        for e, h in zip(ETFS, st.m["fm"].hedge[k]):
            assert pk["hedge"][e] * px[e] == pytest.approx(-pk["qty"] * px[name] * h, rel=1e-9)
    tg = st._targets()
    w = {k: q * px[k] / 1e6 for k, q in tg.items()}
    fm = st.m["fm"]
    ex = sum(w[k] * (fm.stock_exp[st.m["ix"][k]] if k in st.m["ix"] else fm.etf_exp[ETFS.index(k)]) for k in w)
    assert np.abs(ex).max() <= cfg["statistical_arbitrage"]["factor_exposure_limit"] + 1e-9
    assert abs(sum(w.values())) <= cfg["statistical_arbitrage"]["net_limit"] + 1e-9


def test_future_bars_do_not_change_a_decision(setup):
    cfg, p = setup
    got = []
    for corrupt in (False, True):
        st = StatArb(cfg, STOCKS)
        s, now, v = at(st, p, "2023-03-15", 5)
        if corrupt:
            k = p.rows_available(now - st.data_delay)
            for f in p.fields.values():
                f[k:] *= 5
        got.append({x.symbol: x.target_qty for x in st.decide(v, now, s, BookState(1e6, {})).signals})
    assert got[0] == got[1]


def test_overnight_gap_and_first_45_minutes_are_excluded(setup):
    cfg, p = setup
    i = p.first_start_at_or_after(CAL.session("2023-03-14").open)
    for f in ("open", "high", "low", "close"):
        p.fields[f][i:] *= 1.5                                            # a 50% overnight jump
    st = StatArb(cfg, STOCKS)
    _, _, v = at(st, p, "2023-03-15")
    ends, r = st._returns(v, 200)
    assert np.nanmax(np.abs(r)) < 0.05
    t = ends.tz_convert(NY)
    assert (t.hour * 60 + t.minute).min() == 10 * 60 + 30
    cfg["statistical_arbitrage"]["skip_open_minutes"] = 0
    ends, r = StatArb(cfg, STOCKS)._returns(v, 200)
    assert (ends.tz_convert(NY).hour * 60 + ends.tz_convert(NY).minute).min() == 9 * 60 + 45
    assert np.nanmax(np.abs(r)) < 0.05


def test_failed_stock_leg_removes_its_hedge(setup):
    cfg, p = setup
    cfg["statistical_arbitrage"].update(entry=0.8, factor_exposure_limit=1.0, net_limit=1.0)
    st = StatArb(cfg, STOCKS)
    s, now, v = at(st, p, "2023-03-15", 10)
    st.decide(v, now, s, BookState(1e6, {}))
    names = list(st.packages)
    assert len(names) >= 2
    held = {k: q for k, q in st._targets().items() if k != names[0]}      # first stock never filled
    half = names[1]
    held[half] *= 0.5                                                     # second one only half
    before = {k: v2 for k, v2 in st.packages[half]["hedge"].items()}
    assert st._sync(BookState(1e6, held))
    assert names[0] not in st.packages
    assert st.packages[half]["hedge"]["SPY"] == pytest.approx(before["SPY"] * 0.5)


def test_stop_blocks_reentry_and_state_round_trips(setup):
    cfg, p = setup
    st = StatArb(cfg, STOCKS)
    s, now, v = at(st, p, "2023-03-15", 10)
    st.decide(v, now, s, BookState(1e6, {}))
    name = next(iter(st.packages))
    k, pk = st.m["ix"][name], st.packages[name]
    z = st.scores()
    z[k] = -pk["side"] * 4.5
    assert st._exit_reason(name, pk, z, now) == "stop"
    z[k] = -pk["side"] * 0.4
    assert st._exit_reason(name, pk, z, now) == "exit"
    z[k] = np.nan
    assert st._exit_reason(name, pk, z, now) == "model"
    z[k] = -pk["side"] * 2
    assert st._exit_reason(name, pk, z, now) is None
    assert st._exit_reason(name, pk, z, now + pd.Timedelta(days=6)) == "time"
    import json
    new = StatArb(cfg, STOCKS)
    new.set_state(json.loads(json.dumps(st.get_state())))
    assert new.packages == st.packages


def test_backtest_profits_on_true_mean_reversion_before_costs(setup):
    cfg, p = setup
    r = Backtester(cfg, {"min15": p}, CostModel(cfg, ETFS, mult=0.0)).run(StatArb(cfg, STOCKS), "2023-02-15", "2023-03-28")
    assert r.daily["gross"].mean() > 0 and len(r.fills) > 100
    assert (r.fills["fill_time"] >= r.fills["decision_time"]).all()
    assert r.daily["exposure"].max() < 1.1


def test_flatten_overnight_variant(setup):
    cfg, p = setup
    cfg["statistical_arbitrage"]["overnight"] = "flatten"
    r = Backtester(cfg, {"min15": p}, CostModel(cfg, ETFS)).run(StatArb(cfg, STOCKS), "2023-02-15", "2023-03-28")
    assert len(r.fills) > 100 and r.daily["net_exposure"].abs().max() < 1e-9


def test_spinoff_factor_scales_only_earlier_prices_of_that_symbol():
    from qtp.data.load import apply_spinoffs
    t = pd.to_datetime(["2020-04-02 19:45", "2020-04-03 13:30"] * 2, utc=True)
    df = pd.DataFrame({"symbol": ["A", "A", "B", "B"], "t": t, "volume": 5.0,
                       **{k: [100.0, 50.0, 100.0, 50.0] for k in ("open", "high", "low", "close")}})
    out = apply_spinoffs(df, pd.DataFrame({"symbol": ["A"], "date": ["2020-04-03"], "factor": [0.5]}))
    assert out["close"].tolist() == [50.0, 50.0, 100.0, 50.0] and out["volume"].eq(5).all()
