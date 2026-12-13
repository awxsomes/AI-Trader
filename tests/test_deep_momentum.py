import numpy as np
import pandas as pd
import pytest
import torch
from conftest import daily_panel

from qtp.backtesting.costs import CostModel
from qtp.backtesting.engine import Backtester
from qtp.data.load import frames
from qtp.data.panel import MarketView
from qtp.data.calendar import default_calendar
from qtp.strategies.base import BookState
from qtp.strategies.deep_momentum import train as T
from qtp.strategies.deep_momentum.features import Scaler, build, entry_aligned_returns
from qtp.strategies.deep_momentum.model import (DeepMomentumLSTM, loss_fn, neg_sharpe, net_portfolio_returns,
                                                weights_from_signal)
from qtp.strategies.deep_momentum.strategy import DeepMomentum

SYMS = ["SPY", "TLT", "GLD", "EEM"]


@pytest.fixture
def small(cfg):
    c = cfg["deep_momentum"]
    c["universe"] = SYMS
    c["refits"] = ["2017-09-01"]
    c["model"].update(epochs=3, seeds=[1], hidden=4, lookback=21)
    return cfg


@pytest.mark.parametrize("extra", [False, True])
def test_features_are_causal(cfg, extra):
    f = frames(daily_panel(SYMS))
    X, _, vol = build(f, cfg["deep_momentum"], extra)
    k = 600
    g = {n: v.copy() for n, v in f.items()}
    for v in g.values():
        v.iloc[k + 1:] *= 7.0                                 # corrupt the future
    X2, _, vol2 = build(g, cfg["deep_momentum"], extra)
    np.testing.assert_allclose(X[:k + 1], X2[:k + 1])
    np.testing.assert_allclose(vol.iloc[:k + 1], vol2.iloc[:k + 1])
    assert not np.allclose(X[k + 1], X2[k + 1], equal_nan=True)


def test_normalised_return_definition(cfg):
    f = frames(daily_panel(SYMS))
    c = {**cfg["deep_momentum"], "winsor_k": 1e9}
    X, names, _ = build(f, c)
    px, t = f["close"]["SPY"], 700
    sig = px.pct_change().ewm(span=60, min_periods=60).std().iloc[t]
    want = (px.iloc[t] / px.iloc[t - 63] - 1) / (sig * np.sqrt(63))
    assert X[t, 0, names.index("ret_63")] == pytest.approx(want)


def test_labels_start_after_executable_entry():
    f = frames(daily_panel(SYMS, n=10))
    y = entry_aligned_returns(f["open"], f["close"])
    o = f["open"]["SPY"]
    assert y["SPY"].iloc[3] == pytest.approx(o.iloc[5] / o.iloc[4] - 1)     # decided at close 3
    assert y.iloc[-2:].isna().all().all()


def test_scaler_and_split_use_training_rows_only(small):
    f = frames(daily_panel(SYMS))
    c = small["deep_momentum"]
    d = T.make_dataset(f, c, False)
    tr, va, end = T.train_rows(d["dates"], "2017-09-01", 0.1)
    assert tr + T.PURGE == va and d["dates"][end + T.PURGE - 1] < pd.Timestamp("2017-09-01")
    a = T.train_one(d, c, "2017-09-01", 1, True, device="cpu")
    d2 = {**d, "X": d["X"].copy(), "y": d["y"].copy()}
    d2["X"][end:] = 99.0                                       # change everything after the refit
    d2["y"][end:] = 99.0
    b = T.train_one(d2, c, "2017-09-01", 1, True, device="cpu")
    assert a["scaler"] == b["scaler"]
    assert pd.Timestamp(a["scaler"]["upto"]) < d["dates"][va]
    for k in a["state"]:
        assert torch.equal(a["state"][k], b["state"][k])       # also shows seeded training is deterministic


def test_output_is_bounded_and_causal():
    torch.manual_seed(0)
    m = DeepMomentumLSTM(8, 6).eval()
    x = torch.randn(3, 30, 8) * 100
    y = m(x)
    assert y.shape == (3, 30) and (y.abs() <= 1).all()
    x2 = x.clone()
    x2[:, 20:] = 0
    assert torch.allclose(m(x2)[:, :20], y[:, :20])


def test_volatility_scaling_and_gross_cap():
    mask = torch.tensor([True, True, False])
    vol = torch.tensor([0.01, 0.02, 0.01])
    w = weights_from_signal(torch.ones(3), vol, mask, 0.15, 10.0)
    assert w[0] == pytest.approx(0.15 / 252 ** 0.5 / 0.01 / 2)
    assert w[0] == pytest.approx(2 * w[1].item()) and w[2] == 0
    assert weights_from_signal(torch.ones(3), vol, mask, 5.0, 1.0).abs().sum() == pytest.approx(1.0)


def test_cost_aware_loss_matches_hand_calculation(cfg):
    w = torch.tensor([[[0.5, -0.5], [0.2, -0.5], [0.2, 0.1]]])
    r = torch.tensor([[[0.01, 0.02], [0.03, -0.01], [0.00, 0.02]]])
    n = net_portfolio_returns(w, r, torch.ones_like(w, dtype=bool), 0.001)
    want = torch.tensor([[-0.005, 0.2 * 0.03 + 0.005 - 0.001 * 0.3, 0.002 - 0.001 * 0.6]])
    assert torch.allclose(n, want)
    assert neg_sharpe(n) == pytest.approx(-252 ** 0.5 * want.mean().item() / want.std(unbiased=False).item(), rel=1e-4)


def test_higher_cost_worsens_loss_and_has_gradient(cfg):
    c = cfg["deep_momentum"]
    torch.manual_seed(0)
    s = torch.randn(2, 20, 4, requires_grad=True)
    sig, vol, ret = torch.tanh(s), torch.full((2, 20, 4), 0.01), torch.randn(2, 20, 4) * 0.01
    mask = torch.ones(2, 20, 4, dtype=bool)
    lo, hi = loss_fn(sig, vol, ret, mask, c, 0.0), loss_fn(sig, vol, ret, mask, c, 0.01)
    assert hi > lo
    hi.backward()
    assert s.grad.abs().sum() > 0


def _checkpoint(cfg):
    c = cfg["deep_momentum"]
    p = daily_panel(SYMS)
    ck = T.train_one(T.make_dataset(frames(p), c, False), c, c["refits"][0], 1, True, device="cpu")
    path = T.ckpt_path(cfg, "lstm_cost", c["refits"][0], 1)
    T.save_checkpoint(path, ck, c)
    return p, path


def test_checkpoint_reload_and_deterministic_inference(small):
    p, path = _checkpoint(small)
    c = small["deep_momentum"]
    X, _, _ = build(frames(p), c)
    a, b = (T.Ensemble([T.load_checkpoint(path, c)]) for _ in range(2))
    assert a.version == b.version
    np.testing.assert_array_equal(a.signal(X[-21:]), b.signal(X[-21:]))


def test_missing_corrupt_or_mismatched_checkpoint_blocks(small):
    p, path = _checkpoint(small)
    c = small["deep_momentum"]
    with pytest.raises(T.CheckpointError, match="different feature settings"):
        T.load_checkpoint(path, {**c, "vol_span": 30})
    ck = torch.load(path, weights_only=True)
    ck["state"]["out.bias"] += 1
    torch.save(ck, path)
    with pytest.raises(T.CheckpointError, match="corrupted"):
        T.load_checkpoint(path, c)
    path.write_bytes(b"junk")
    with pytest.raises(T.CheckpointError, match="unreadable"):
        T.load_checkpoint(path, c)
    path.unlink()
    st = DeepMomentum(small, "lstm_cost")
    s = default_calendar().session("2017-11-01")
    with pytest.raises(T.CheckpointError, match="missing"):
        st.decide(MarketView({"daily": p}, s.open), s.open, s, BookState(1e5, {}))


def test_precomputed_path_equals_live_path_and_stamps_signals(small):
    p, _ = _checkpoint(small)
    s = default_calendar().session("2017-11-01")
    v = MarketView({"daily": p}, s.open)
    a = DeepMomentum(small, "lstm_cost").decide(v, s.open, s, BookState(1e5, {}))
    b = DeepMomentum(small, "lstm_cost", precompute=p).decide(v, s.open, s, BookState(1e5, {}))
    np.testing.assert_allclose([x.target_weight for x in a.signals], [x.target_weight for x in b.signals], atol=2e-4)
    x = a.signals[0]
    assert x.event_time == default_calendar().previous(s.date).close      # yesterday's close, not today's
    assert x.model_version.startswith("lstm_cost-2017-09-01-")


def test_trend_rule_holds_overnight_and_profits_in_a_trend(cfg):
    cfg["deep_momentum"]["universe"] = SYMS
    p = daily_panel(SYMS, drift=0.002)
    r = Backtester(cfg, {"daily": p}, CostModel(cfg, SYMS)).run(DeepMomentum(cfg, "sign", precompute=p), "2016-06-01",
                                                               "2018-01-31")
    assert r.daily["net"].mean() > 0 and (r.daily["net_exposure"] > 0).mean() > 0.9
    assert (r.fills["fill_time"] >= r.fills["decision_time"]).all()
    assert (r.risk_events["rule"] == "forced_liquidation").sum() == 0
