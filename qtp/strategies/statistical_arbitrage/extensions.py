"""Separately testable extensions from the course project.

1. Kalman filter with EM for an OU process observed with noise:
       x' = a x + b + w,  w ~ N(0, q);     y = x + v,  v ~ N(0, r)
2. Optimal position of Boguslavsky & Boguslavskaya (2004), as given on page 8 of
   2010p4.pdf. Verified here: with C(t) = cosh(nu t) + nu sinh(nu t) the printed
   C' is the exact derivative, D = C'/C solves D' = nu^2 - D^2 with
   D(0) = nu^2 = 1/(1 - gamma) (the myopic limit) and D(inf) = nu.

   Note on gamma: for U = W^gamma / gamma, gamma -> 0 is LOGARITHMIC utility, not
   risk neutrality as the report's text says; risk neutrality is gamma = 1, which
   the formula excludes. Only gamma < 0 (more averse than log) is allowed here.
"""
from __future__ import annotations

import numpy as np

from qtp.strategies.statistical_arbitrage.ou import OU, fit_mle, from_ar1


def kalman_smooth(y, a, b, q, r, m0, p0):
    n = len(y)
    mf, pf, mp, pp = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    ll, m, p = 0.0, m0, p0
    for t in range(n):
        if t:
            m, p = a * m + b, a * a * p + q
        mp[t], pp[t] = m, p
        s = p + r
        e, k = y[t] - m, p / s
        ll -= 0.5 * (np.log(2 * np.pi * s) + e * e / s)
        m, p = m + k * e, (1 - k) * p
        mf[t], pf[t] = m, p
    ms, ps, cov = mf.copy(), pf.copy(), np.zeros(n)        # cov[t] = Cov(x_t, x_t-1 | y)
    for t in range(n - 2, -1, -1):
        j = pf[t] * a / pp[t + 1]
        ms[t] = mf[t] + j * (ms[t + 1] - mp[t + 1])
        ps[t] = pf[t] + j * j * (ps[t + 1] - pp[t + 1])
        cov[t + 1] = j * ps[t + 1]
    return ms, ps, cov, ll, mf


def fit_em(y: np.ndarray, dt: float = 1.0, iters: int = 200, tol: float = 1e-6) -> dict:
    """EM started from the maximum-likelihood estimate, as the report advises.
    Returns the latent OU parameters, observation noise and filtered state."""
    y = np.asarray(y, float)
    scale = y.std()
    if not scale > 0:
        raise ValueError("constant series")
    z = y / scale
    o: OU = fit_mle(z)
    a = float(np.clip(o.a[0], 0.05, 0.999))
    b, v = float(z.mean() * (1 - a)), float(o.sd_eps[0] ** 2)
    q, r, m0, p0, prev, path = 0.7 * v, 0.3 * v, z[0], z.var(), -np.inf, []
    for _ in range(iters):
        ms, ps, cov, ll, _ = kalman_smooth(z, a, b, q, r, m0, p0)
        path.append(ll)
        if ll - prev < tol * abs(ll):
            break
        prev, n = ll, len(z) - 1
        sx, sy = ms[:-1].sum(), ms[1:].sum()
        sxx = (ms[:-1] ** 2 + ps[:-1]).sum()
        sxy = (ms[1:] * ms[:-1] + cov[1:]).sum()
        syy = (ms[1:] ** 2 + ps[1:]).sum()
        a = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        b = (sy - a * sx) / n
        q = max((syy - 2 * a * sxy - 2 * b * sy + a * a * sxx + 2 * a * b * sx + n * b * b) / n, 1e-12)
        r = max(((z - ms) ** 2 + ps).mean(), 1e-12)
        m0, p0 = ms[0], max(ps[0], 1e-12)
    *_, ll, mf = kalman_smooth(z, a, b, q, r, m0, p0)
    return {"ou": from_ar1(a, b * scale, q * scale ** 2, dt), "obs_var": r * scale ** 2,
            "loglik": path, "state": mf * scale}


def D(tau, gamma: float):
    if not gamma < 0:
        raise ValueError("gamma must be negative (more risk-averse than log utility)")
    nu = 1 / np.sqrt(1 - gamma)
    t = np.tanh(nu * np.asarray(tau, float))            # ratio form; cosh would overflow
    return (nu * t + nu ** 2) / (1 + nu * t)


def optimal_fraction(x, ou_kappa, ou_mu, ou_sigma, horizon, gamma, max_leverage=np.inf):
    """Dollars in the spread per dollar of wealth; negative = short the spread.

    Units: x is a cumulative log-return residual, kappa and horizon share a time
    unit. Normalising X' = (X - mu) sqrt(kappa)/sigma and t' = kappa t gives
    alpha'/W = -X' D(t'), and alpha = alpha' sqrt(kappa)/sigma in dollars.
    The solution assumes continuous, costless trading, so it is capped."""
    xn = (np.asarray(x, float) - ou_mu) * np.sqrt(ou_kappa) / ou_sigma
    f = -xn * D(ou_kappa * horizon, gamma) * np.sqrt(ou_kappa) / ou_sigma
    return np.clip(f, -max_leverage, max_leverage)
