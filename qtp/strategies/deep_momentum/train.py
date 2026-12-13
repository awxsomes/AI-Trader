"""Walk-forward training with frozen checkpoints.

For a refit dated D, only labels that are fully realised before D are used: the
label of row t ends at the open of t+2, so rows whose label window reaches D
are purged. The most recent 10% of those rows form the validation block, again
separated from training by a purge of two rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qtp.config import fingerprint, var_dir
from qtp.strategies.deep_momentum.features import Scaler, build, entry_aligned_returns
from qtp.strategies.deep_momentum.model import DeepMomentumLSTM, loss_fn

PURGE = 2
VARIANTS = {"lstm": dict(extra=False, cost=False), "lstm_cost": dict(extra=False, cost=True),
            "lstm_plus": dict(extra=True, cost=True)}


class CheckpointError(RuntimeError):
    pass


def make_dataset(fields: dict[str, pd.DataFrame], c: dict, extra: bool) -> dict:
    X, names, vol = build(fields, c, extra)
    y = entry_aligned_returns(fields["open"], fields["close"]).to_numpy(float)
    v = vol.to_numpy(float)
    return dict(X=X, names=names, vol=v, y=y, dates=fields["close"].index,
                usable=np.isfinite(X).all(-1) & np.isfinite(v))


def train_rows(dates: pd.DatetimeIndex, refit: str, val_fraction: float) -> tuple[int, int, int]:
    """(end of training, start of validation, end of validation), exclusive ends."""
    end = int(dates.searchsorted(pd.Timestamp(refit), side="left")) - PURGE
    val = int(end * (1 - val_fraction))
    return val - PURGE, val, end


def _windows(lo, hi, L, offset=0):
    return np.arange(lo + offset, hi - L + 1, L)


def train_one(data: dict, c: dict, refit: str, seed: int, use_cost: bool, device=None, hp: dict | None = None,
              log=None) -> dict:
    m = {**c["model"], **(hp or {})}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_end, va, va_end = train_rows(data["dates"], refit, m["val_fraction"])
    first = int(np.argmax(data["usable"].any(1)))
    L = m["lookback"]
    if tr_end - first < 5 * L or va_end - va < L:
        raise ValueError("not enough history before the refit date")
    scaler = Scaler().fit(data["X"][first:tr_end], str(data["dates"][tr_end - 1].date()))
    ok = data["usable"] & np.isfinite(data["y"])
    T = lambda a, dt=torch.float32: torch.as_tensor(np.nan_to_num(a), dtype=dt, device=device)
    X, vol, y, mask = T(scaler.transform(data["X"])), T(data["vol"]), T(data["y"]), T(ok, torch.bool)
    cost = m["cost_bps"] * 1e-4 if use_cost else 0.0
    N = X.shape[1]

    def batch(starts):
        ix = torch.as_tensor(starts[:, None] + np.arange(L), device=device)
        xb = X[ix]                                              # (B, L, N, F)
        B = xb.shape[0]
        sig = model(xb.permute(0, 2, 1, 3).reshape(B * N, L, -1)).reshape(B, N, L).permute(0, 2, 1)
        return loss_fn(sig, vol[ix], y[ix], mask[ix], c, cost)

    model = DeepMomentumLSTM(X.shape[-1], m["hidden"], m["layers"], m["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=m["lr"])
    vstarts = _windows(va, va_end, L, (va_end - va) % L)        # windows end at the newest data
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(m["epochs"]):
        model.train()
        starts = rng.permutation(_windows(first, tr_end, L // 3, int(rng.integers(L // 3))))
        starts = starts[starts + L <= tr_end]
        tot = []
        for k in range(0, len(starts), m["batch_windows"]):
            opt.zero_grad()
            l = batch(starts[k:k + m["batch_windows"]])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), m["max_grad_norm"])
            opt.step()
            tot.append(l.item())
        model.eval()
        with torch.no_grad():
            v = batch(vstarts).item()
        hist.append((float(np.mean(tot)), v))
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= m["patience"]:
                break
    if best_state is None:
        raise RuntimeError("training produced no finite validation loss")
    if log:
        log(f"    refit {refit} seed {seed}: {len(hist)} epochs, validation Sharpe {-best:.2f}")
    return {"state": best_state, "arch": model.arch, "scaler": scaler.state(), "features": data["names"],
            "lookback": L, "seed": seed, "refit": refit, "val_sharpe": -best, "hp": {k: m[k] for k in
            ("hidden", "dropout", "lr", "layers")}, "epochs": len(hist), "use_cost": use_cost,
            "torch": str(torch.__version__)}


def ckpt_path(cfg, variant, refit, seed) -> Path:
    return var_dir(cfg, "models", "deep_momentum") / f"{variant}_{refit}_s{seed}.ckpt"


def _digest(ck) -> str:
    h = hashlib.sha256()
    for k in sorted(ck["state"]):
        h.update(k.encode() + ck["state"][k].numpy().tobytes())
    h.update(json.dumps([ck["arch"], ck["scaler"], ck["features"], ck["lookback"]], sort_keys=True).encode())
    return h.hexdigest()[:16]


def feature_config(c: dict) -> str:
    return fingerprint({k: c[k] for k in ("vol_span", "return_horizons", "macd_pairs", "winsor_halflife", "winsor_k")})


def save_checkpoint(path: Path, ck: dict, c: dict):
    ck = {**ck, "feature_config": feature_config(c), "digest": _digest(ck)}
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, c: dict) -> dict:
    """Missing, damaged or mismatched checkpoints raise. Nothing falls back to
    an untrained network."""
    if not path.exists():
        raise CheckpointError(f"checkpoint missing: {path.name}; run: python -m qtp train")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        good = ck["digest"] == _digest(ck)
    except Exception as e:
        raise CheckpointError(f"checkpoint unreadable: {path.name} ({type(e).__name__})") from None
    if not good:
        raise CheckpointError(f"checkpoint corrupted: {path.name}")
    if ck["feature_config"] != feature_config(c):
        raise CheckpointError(f"checkpoint {path.name} was trained with different feature settings")
    return ck


class Ensemble:
    """Average signal of the seeds trained at one refit date."""

    def __init__(self, cks: list[dict]):
        if not cks:
            raise CheckpointError("no checkpoints")
        self.cks, self.models = cks, []
        for ck in cks:
            net = DeepMomentumLSTM(**ck["arch"])
            net.load_state_dict(ck["state"])
            self.models.append((net.eval(), Scaler.from_state(ck["scaler"])))
        self.lookback, self.features, self.refit = cks[0]["lookback"], cks[0]["features"], cks[0]["refit"]
        self.version = f"{self.refit}-" + hashlib.sha256("".join(k["digest"] for k in cks).encode()).hexdigest()[:10]

    @torch.no_grad()
    def signal(self, window: np.ndarray) -> np.ndarray:
        """(lookback, N, F) raw features -> (N,) signals for the last row."""
        outs = []
        for net, sc in self.models:
            x = torch.as_tensor(sc.transform(window), dtype=torch.float32).permute(1, 0, 2)
            outs.append(net(x)[:, -1].numpy())
        return np.mean(outs, axis=0)


def search(data, c, refit, use_cost, log=print) -> tuple[dict, list]:
    """Random search scored on the validation block of the FIRST refit only, so
    that later evaluation periods play no part in the choice."""
    sp, rng = c["search"], np.random.default_rng(0)
    grid = [dict(hidden=h, dropout=d, lr=l) for h in sp["hidden"] for d in sp["dropout"] for l in sp["lr"]]
    trials = []
    for i in rng.permutation(len(grid))[:sp["trials"]]:
        ck = train_one(data, c, refit, seed=0, use_cost=use_cost, hp=grid[i])
        trials.append({**grid[i], "val_sharpe": ck["val_sharpe"]})
        log(f"    search {grid[i]} -> validation Sharpe {ck['val_sharpe']:.2f}")
    best = max(trials, key=lambda t: t["val_sharpe"])
    return {k: best[k] for k in ("hidden", "dropout", "lr")}, trials


def train_all(cfg, fields, variants=None, log=print) -> dict:
    c, report = cfg["deep_momentum"], {}
    for v in variants or VARIANTS:
        spec = VARIANTS[v]
        data = make_dataset(fields, c, spec["extra"])
        hp, trials = search(data, c, c["refits"][0], spec["cost"], log)
        log(f"  {v}: chosen {hp}")
        rows = []
        for r in c["refits"]:
            for seed in c["model"]["seeds"]:
                ck = train_one(data, c, r, seed, spec["cost"], hp=hp, log=log)
                save_checkpoint(ckpt_path(cfg, v, r, seed), ck, c)
                rows.append({"refit": r, "seed": seed, "val_sharpe": ck["val_sharpe"], "epochs": ck["epochs"],
                             "scaler_upto": ck["scaler"]["upto"]})
        report[v] = {"hp": hp, "trials": trials, "fits": rows}
    (var_dir(cfg, "models", "deep_momentum") / "training.json").write_text(json.dumps(report, indent=1))
    return report
