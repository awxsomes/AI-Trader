"""Factor models and hedges for the residual strategies.

Every model is written in one form, in raw return units:
    r_i = alpha_i + sum_k B[i, k] r_k + eps_i
so a residual is always ACTUAL MINUS PREDICTED. A positive cumulative residual
means stock i is rich and is sold. (The Stanford report subtracts actual from
predicted; with that convention the trade directions would be mirrored.)

PCA (Avellaneda & Lee 2010, section 2.1): eigenvectors v of the correlation
matrix of standardised returns; eigenportfolio weights Q = v / sigma; factor
returns F = R Q; betas from regressing each stock on F with an intercept.
PLS (Blokker et al. 2010): one PLS1 regression per stock on all other stocks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class FactorModel:
    kind: str
    alpha: np.ndarray           # (n,)
    B: np.ndarray               # (n, n) loadings on stock returns
    hedge: np.ndarray           # (n, m) ETF weights replicating B's basket
    hedge_r2: np.ndarray        # (n,) share of basket variance the ETFs explain
    r2: np.ndarray              # (n,) in-sample fit of the factor model
    V: np.ndarray               # (n, p) PCA eigenvectors, sign-aligned
    explained: np.ndarray       # (p,) variance shares
    stock_exp: np.ndarray       # (n, p) PCA factor exposure, in market-volatility units
    etf_exp: np.ndarray         # (m, p)

    def residuals(self, R: np.ndarray) -> np.ndarray:
        """(T, n) stock returns -> (T, n) residual returns."""
        return R - self.alpha - R @ self.B.T


def align(V: np.ndarray, prev: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Match order and sign to the previous refit; eigenvectors are only defined
    up to sign, and close eigenvalues can swap places. Returns the aligned
    vectors and the absolute cosine of each with its predecessor."""
    if prev is None or prev.shape != V.shape:
        s = np.sign(V.sum(0))
        return V * np.where(s == 0, 1, s), np.full(V.shape[1], np.nan)
    C = prev.T @ V
    r, c = linear_sum_assignment(-np.abs(C))
    s = np.sign(C[r, c])
    return V[:, c] * np.where(s == 0, 1, s), np.abs(C[r, c])


def subspace_overlap(A: np.ndarray, B: np.ndarray) -> float:
    """Mean squared cosine of the principal angles; 1 = same factor space."""
    return float((np.linalg.svd(A.T @ B, compute_uv=False) ** 2).mean())


def _ols(F: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intercepts (n,) and slopes (n, p) of each column of Y on F."""
    fm, ym = F.mean(0), Y.mean(0)
    b = np.linalg.lstsq(F - fm, Y - ym, rcond=None)[0].T
    return ym - b @ fm, b


def pls1_all(Z: np.ndarray, m: int) -> np.ndarray:
    """PLS1 coefficients for every column on all the others, standardised data.

    PLS1 with m components equals m conjugate-gradient steps on the normal
    equations (Helland 1988), which lets all targets be solved at once. Column i
    of the result has coefficient i fixed at zero: a stock never predicts itself.
    """
    n = Z.shape[1]
    S, M = Z.T @ Z, 1.0 - np.eye(n)
    R = M * S                                    # X'y for each target
    coef, P, rr = np.zeros((n, n)), R.copy(), (R * R).sum(0)
    floor = rr * 1e-20
    basis = [R / np.sqrt(np.maximum(rr, 1e-300))]
    for _ in range(min(m, n - 1)):
        AP = M * (S @ P)
        d = (P * AP).sum(0)
        live = (rr > floor) & (d > 0)
        a = np.where(live, rr / np.where(d > 0, d, 1), 0.0)
        coef += a * P
        R = R - a * AP
        for q in basis:                          # keep residuals orthogonal
            R = R - q * (q * R).sum(0)
        new = (R * R).sum(0)
        basis.append(R / np.sqrt(np.maximum(new, 1e-300)))
        P = np.where(live, R + (new / np.where(rr > 0, rr, 1)) * P, 0.0)
        rr = np.where(live, new, 0.0)
    return coef


def fit(kind: str, R: np.ndarray, E: np.ndarray, n_factors: int, pls_components: int,
        prev_V: np.ndarray | None = None) -> tuple[FactorModel, np.ndarray]:
    """R: (T, n) stock returns, E: (T, m) ETF returns over the training window.
    All scaling is estimated inside this window only."""
    mu, sd = R.mean(0), R.std(0)
    if (sd <= 0).any():
        raise ValueError("a stock has no variation in the window")
    Z = (R - mu) / sd
    lam, vec = np.linalg.eigh(Z.T @ Z / len(Z))
    order = np.argsort(lam)[::-1][:n_factors]
    V, cosines = align(vec[:, order], prev_V)
    explained = np.sort(lam)[::-1][:n_factors] / lam.sum()
    Q = V / sd[:, None]                          # eigenportfolio weights
    F = R @ Q
    a_pca, beta = _ols(F, R)
    if kind == "pca":
        alpha, B = a_pca, beta @ Q.T
    elif kind == "pls":
        C = pls1_all(Z, pls_components).T        # (target, predictor)
        B = C * sd[:, None] / sd[None, :]
        alpha = mu - B @ mu
    else:
        raise ValueError("factor_model must be pca or pls")
    resid = R - alpha - R @ B.T
    basket = R @ B.T
    a_h, hedge = _ols(E, basket)
    err = basket - a_h - E @ hedge.T
    unit = F.std(0) / R.mean(1).std()            # exposures in market-volatility units
    _, etf_beta = _ols(F, E)
    return FactorModel(kind, alpha, B, hedge, 1 - err.var(0) / np.maximum(basket.var(0), 1e-300),
                       1 - resid.var(0) / R.var(0), V, explained, beta * unit, etf_beta * unit), cosines
