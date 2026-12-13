"""Performance statistics from DAILY portfolio returns. Trades are summarised
separately and never treated as independent observations for risk ratios."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252


def sharpe(r) -> float:
    r = np.asarray(r, float)
    s = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / s * np.sqrt(ANN)) if s > 0 else np.nan


def max_drawdown(r) -> float:
    e = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, float))])
    return float((e / np.maximum.accumulate(e) - 1).min())


def bootstrap_sharpe(r, n=2000, block=21, seed=0) -> tuple[float, float]:
    """95% interval from a circular block bootstrap (keeps autocorrelation)."""
    r, rng = np.asarray(r, float), np.random.default_rng(seed)
    if len(r) < 3 * block or r.std() == 0:
        return np.nan, np.nan
    k = int(np.ceil(len(r) / block))
    ix = (rng.integers(len(r), size=(n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(r)] % len(r)
    b = r[ix]
    s = b.mean(1) / b.std(1, ddof=1) * np.sqrt(ANN)
    return tuple(float(x) for x in np.percentile(s, [2.5, 97.5]))


def prob_sharpe(r, benchmark_daily: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado)."""
    r = np.asarray(r, float)
    if len(r) < 30 or r.std() == 0:
        return np.nan
    sr, g3, g4 = r.mean() / r.std(ddof=1), stats.skew(r), stats.kurtosis(r, fisher=False)
    v = max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12)
    return float(stats.norm.cdf((sr - benchmark_daily) * np.sqrt(len(r) - 1) / np.sqrt(v)))


def deflated_sharpe(r, trial_sharpes_annual) -> float:
    """PSR against the best Sharpe expected by luck from this many variants."""
    t = np.asarray([x for x in trial_sharpes_annual if np.isfinite(x)]) / np.sqrt(ANN)
    if len(t) < 2:
        return prob_sharpe(r)
    g, n = 0.5772156649, len(t)
    e = t.std(ddof=1) * ((1 - g) * stats.norm.ppf(1 - 1 / n) + g * stats.norm.ppf(1 - 1 / (n * np.e)))
    return prob_sharpe(r, e)


def summary(res, spy: pd.Series | None = None) -> dict:
    d = res.daily
    r, yrs = d["net"], len(d) / ANN
    tot = float((1 + r).prod())
    down = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(ANN)
    c, mdd = res.closed["pnl"], max_drawdown(r)
    cagr = tot ** (1 / yrs) - 1 if tot > 0 and yrs > 0 else -1.0
    lo, hi = bootstrap_sharpe(r)
    beta = np.nan
    if spy is not None:
        j = pd.concat([r, spy], axis=1, join="inner").dropna()
        beta = float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var())
    loss = -c[c < 0].sum()
    return {
        "days": len(d), "ann_return_net": cagr, "ann_return_gross": float((1 + d["gross"]).prod() ** (1 / yrs) - 1),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(ANN)), "sharpe_net": sharpe(r), "sharpe_gross": sharpe(d["gross"]),
        "sharpe_lo95": lo, "sharpe_hi95": hi, "psr": prob_sharpe(r),
        "sortino": float(r.mean() * ANN / down) if down > 0 else np.nan, "max_drawdown": mdd,
        "calmar": cagr / -mdd if mdd < 0 else np.nan, "beta_spy": beta,
        "turnover_daily": float(d["turnover"].mean()), "cost_annual": float(d["cost"].mean() * ANN),
        "gross_exposure": float(d["exposure"].mean()), "capital_use": float((d["exposure"] > 0.01).mean()),
        "closing_trades": len(c), "win_rate": float((c > 0).mean()) if len(c) else np.nan,
        "profit_factor": float(c[c > 0].sum() / loss) if loss > 0 else np.nan,
        "expectancy_bps": float(c.sum() / res.closed["notional"].sum() * 1e4) if len(c) else np.nan,
        "avg_holding_days": float(res.closed["holding_days"].mean()) if len(c) else np.nan,
        "risk_events": len(res.risk_events)}


def by_group(r: pd.Series, key: pd.Series) -> pd.DataFrame:
    g = pd.concat([r.rename("r"), key.rename("k")], axis=1, join="inner").dropna().groupby("k")["r"]
    return pd.DataFrame({"days": g.size(), "ann_mean": g.mean() * ANN, "sharpe": g.apply(sharpe)})
