"""Strategy A: daily volatility-scaled time-series momentum, rule-based or LSTM.

Decisions are made at the session open from bars completed the day before, and
executed at that open in simulation or a few minutes later in live modes.
Positions are held overnight.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from qtp.config import fingerprint
from qtp.strategies.base import Decision, Signal, Strategy
from qtp.strategies.deep_momentum.features import build, macd_position
from qtp.strategies.deep_momentum.model import weights_from_signal
from qtp.strategies.deep_momentum.train import VARIANTS, Ensemble, ckpt_path, load_checkpoint

RULES = ("long_only", "sign", "macd")
WARMUP = 1500       # sessions of history fed to the features; EWM tails are negligible beyond


class DeepMomentum(Strategy):
    id = "deep_momentum"
    exec_panel = "daily"

    def __init__(self, cfg: dict, variant: str, precompute=None, seeds=None):
        """precompute: full panel used to build features once for long backtests.
        Features are causal, and a test checks that this equals the live path."""
        self.cfg, self.c, self.variant = cfg, cfg["deep_momentum"], variant
        self.live_delay = pd.Timedelta(minutes=self.c["entry_minutes_after_open"])
        self.seeds = seeds or self.c["model"]["seeds"]
        if variant not in RULES and variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant}")
        self.extra = variant in VARIANTS and VARIANTS[variant]["extra"]
        self._ens: dict[str, Ensemble] = {}
        self._pre = None
        if precompute is not None:
            X, names, vol = build(self._frames(precompute.fields, precompute.symbols), self.c, self.extra)
            self._pre = (precompute, X, names, vol.to_numpy())

    @staticmethod
    def _frames(fields, symbols):
        return {k: pd.DataFrame(v, columns=symbols) for k, v in fields.items()}

    def ensemble(self, date) -> Ensemble:
        """The newest refit dated on or before `date`."""
        r = [x for x in self.c["refits"] if pd.Timestamp(x) <= date]
        if not r:
            raise ValueError("no model refit precedes this date")
        if r[-1] not in self._ens:
            self._ens[r[-1]] = Ensemble([load_checkpoint(ckpt_path(self.cfg, self.variant, r[-1], k), self.c)
                                         for k in self.seeds])
        return self._ens[r[-1]]

    def schedule(self, s):
        return [s.open]

    def decide(self, view, now, s, book):
        syms, k = view.symbols("daily"), view.count("daily")
        if self._pre is not None:
            panel, X, names, vol = self._pre
            if panel is not view._panels["daily"]:
                raise ValueError("precomputed features belong to another panel")
            X, vol, close = X[max(0, k - 300):k], vol[k - 1], view.history("daily", "close", 1)[-1]
        else:
            f = {n: view.history("daily", n, WARMUP) for n in ("open", "high", "low", "close", "volume")}
            X, names, v = build(self._frames(f, syms), self.c, self.extra)
            vol, close = v.to_numpy()[-1], f["close"][-1]
        ens = None
        if self.variant in RULES:
            x = X[-1]
            if self.variant == "long_only":
                sig = np.ones(len(syms))
            elif self.variant == "sign":
                sig = np.sign(x[:, names.index("ret_252")])
            else:
                cols = [names.index(f"macd_{a}_{b}") for a, b in self.c["macd_pairs"]]
                sig = macd_position(x[:, cols].mean(1))
            ok = np.isfinite(x).all(-1)
            version = f"{self.variant}-{fingerprint(self.c['macd_pairs'])}"
        else:
            ens = self.ensemble(s.date)
            if names != ens.features:
                raise ValueError("feature list differs from the checkpoint")
            win = X[-ens.lookback:]
            ok = np.isfinite(win).all((0, 2)) & (len(win) == ens.lookback)
            sig = np.zeros(len(syms))
            if ok.any():
                sig[ok] = ens.signal(win[:, ok])
            version = f"{self.variant}-{ens.version}"
        ok &= np.isfinite(vol) & np.isfinite(close)
        if not ok.any():
            return None
        w = weights_from_signal(torch.as_tensor(np.nan_to_num(sig), dtype=torch.float64),
                                torch.as_tensor(np.nan_to_num(vol, nan=1.0), dtype=torch.float64),
                                torch.as_tensor(ok), self.c["vol_target_asset"], self.c["gross_cap"]).numpy()
        ev, expiry = view.ends("daily")[-1], s.close
        return Decision([Signal(self.id, a, ev, now, f"{self.variant} signal {sig[i]:+.3f}", version, expiry,
                                target_weight=float(w[i]), confidence=float(abs(sig[i])))
                         for i, a in enumerate(syms) if ok[i]], band=self.c["rebalance_band"],
                        diagnostics={"gross": float(np.abs(w).sum())})
