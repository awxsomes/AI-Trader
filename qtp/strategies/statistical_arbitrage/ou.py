"""Ornstein-Uhlenbeck estimation: dX = kappa (mu - X) dt + sigma dW.

Exact discretisation with spacing dt:  X' = a X + b + e,  a = exp(-kappa dt)
  kappa = -ln(a) / dt,  mu = b / (1 - a),  sigma = sd(e) sqrt(2 kappa / (1 - a^2))
  half-life = ln 2 / kappa,  equilibrium sd = sigma / sqrt(2 kappa) = sd(e) / sqrt(1 - a^2)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OU:
    """Arrays with one entry per series. Invalid series hold NaN parameters."""
    a: np.ndarray
    b: np.ndarray
    sd_eps: np.ndarray
    tstat: np.ndarray           # Dickey-Fuller t-statistic of (a - 1), with constant
    kappa: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    sd_eq: np.ndarray
    half_life: np.ndarray
    valid: np.ndarray           # 0 < a < 1 and positive finite variance


def from_ar1(a, b, var_eps, dt, tstat=None) -> OU:
    a, b, v = np.atleast_1d(a).astype(float), np.atleast_1d(b).astype(float), np.atleast_1d(var_eps).astype(float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(v) & (a > 0) & (a < 1) & (v > 0)
    aa = np.where(ok, a, 0.5)
    kappa = -np.log(aa) / dt
    out = dict(kappa=kappa, mu=b / (1 - aa), sigma=np.sqrt(np.abs(v) * 2 * kappa / (1 - aa ** 2)),
               sd_eq=np.sqrt(np.abs(v) / (1 - aa ** 2)), half_life=np.log(2) / kappa)
    out = {k: np.where(ok, x, np.nan) for k, x in out.items()}
    t = np.full(a.shape, np.nan) if tstat is None else np.atleast_1d(tstat)
    return OU(a=a, b=b, sd_eps=np.sqrt(np.abs(v)), tstat=t, valid=ok, **out)


def fit_ols(X: np.ndarray, dt: float = 1.0, mle: bool = False) -> OU:
    """Least squares on consecutive values, for each column of X (T, n).

    mle=True divides the error variance by n (conditional maximum likelihood)
    instead of n - 2. The slope and intercept are identical under both, as the
    course report also found."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    x, y = X[:-1], X[1:]
    n = len(x)
    if n < 10:
        raise ValueError("series too short")
    xm, ym = x.mean(0), y.mean(0)
    sxx = ((x - xm) ** 2).sum(0)
    with np.errstate(all="ignore"):
        a = ((x - xm) * (y - ym)).sum(0) / sxx
        b = ym - a * xm
        sse = ((y - a * x - b) ** 2).sum(0)
        t = (a - 1) / np.sqrt(sse / (n - 2) / sxx)
    return from_ar1(a, b, sse / (n if mle else n - 2), dt, t)


def fit_mle(X: np.ndarray, dt: float = 1.0) -> OU:
    return fit_ols(X, dt, mle=True)


def mean_shift(X: np.ndarray, ou: OU) -> np.ndarray:
    """Change of the average level between the two halves of the window, in
    equilibrium standard deviations: a simple parameter-stability measure."""
    h = len(X) // 2
    return np.abs(X[h:].mean(0) - X[:h].mean(0)) / ou.sd_eq


def simulate(kappa, mu, sigma, dt, n, x0=None, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    a = np.exp(-kappa * dt)
    s = sigma * np.sqrt((1 - a ** 2) / (2 * kappa))
    x = np.empty(n)
    x[0] = mu + rng.normal() * sigma / np.sqrt(2 * kappa) if x0 is None else x0
    e = rng.normal(size=n) * s
    for t in range(1, n):
        x[t] = a * x[t - 1] + mu * (1 - a) + e[t]
    return x
