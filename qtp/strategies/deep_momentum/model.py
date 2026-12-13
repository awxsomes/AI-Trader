"""LSTM, portfolio construction and the cost-aware negative Sharpe loss.

Units: returns are simple daily returns; cost is a fraction of traded notional
(basis points x 1e-4); Sharpe is annualised with sqrt(252).

Portfolio aggregation (default): for each training window and each day, the
signal X in [-1, 1] becomes a weight w = X * (sigma_tgt / sigma_t) / N_t, the
whole book is scaled down if sum|w| exceeds the gross cap, and the day's net
return is  sum_i w_i r_i - c * sum_i |w_i,t - w_i,t-1|.  Mean and standard
deviation are taken over all (window, day) pairs in the batch. This optimises
the traded portfolio and therefore uses the weights that are really traded.
"pooled" instead pools every (asset, day) return as in the paper's eq. 16.
"""
from __future__ import annotations

import torch
from torch import nn

ANN = 252 ** 0.5


class DeepMomentumLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int = 20, layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.arch = dict(n_features=n_features, hidden=hidden, layers=layers, dropout=dropout)
        self.p = dropout
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden, 1)

    def _mask(self, x):
        """The same mask at every time step (Gal & Ghahramani), applied to inputs
        and outputs. The paper also masks recurrent states; torch's fused LSTM
        does not expose them, so that part is omitted."""
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        return x * torch.bernoulli(torch.full_like(x[:, :1], keep)) / keep

    def forward(self, x):                       # (batch, time, features) -> (batch, time)
        h, _ = self.lstm(self._mask(x))
        return torch.tanh(self.out(self._mask(h))).squeeze(-1)


def weights_from_signal(sig, vol_daily, mask, target_annual: float, gross_cap: float):
    """(..., N) signals -> portfolio weights; `mask` marks usable assets."""
    n = mask.sum(-1, keepdim=True).clamp(min=1)
    w = torch.where(mask, sig * (target_annual / ANN) / vol_daily.clamp(min=1e-4), torch.zeros_like(sig)) / n
    gross = w.abs().sum(-1, keepdim=True)
    return w * torch.clamp(gross_cap / gross.clamp(min=1e-8), max=1.0)


def net_portfolio_returns(w, ret, mask, cost: float):
    """w, ret, mask: (B, T, N). Turnover cost from the second day of a window;
    the first day's cost is unknown within a window and left out."""
    r = torch.where(mask, ret, torch.zeros_like(ret))
    g = (w * r).sum(-1)
    turn = (w[:, 1:] - w[:, :-1]).abs().sum(-1)
    return torch.cat([g[:, :1], g[:, 1:] - cost * turn], dim=1)


def neg_sharpe(x, eps: float = 1e-8):
    return -ANN * x.mean() / (x.std(unbiased=False) + eps)


def loss_fn(sig, vol, ret, mask, c: dict, cost: float):
    if c["model"]["loss_aggregation"] == "pooled":
        scaled = sig * (c["vol_target_asset"] / ANN) / vol.clamp(min=1e-4)
        r = scaled * ret
        turn = torch.zeros_like(r)
        turn[:, 1:] = (scaled[:, 1:] - scaled[:, :-1]).abs()
        return neg_sharpe((r - cost * turn)[mask])
    w = weights_from_signal(sig, vol, mask, c["vol_target_asset"], c["gross_cap"])
    return neg_sharpe(net_portfolio_returns(w, ret, mask, cost))
