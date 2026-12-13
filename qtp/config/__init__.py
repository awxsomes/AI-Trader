"""Configuration loading. Secrets never live here, only in the environment."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STRATEGIES = ("deep_momentum", "intraday_momentum", "statistical_arbitrage")


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    cfg = _merge(cfg, overrides or {})
    if set(cfg["allocation"]) != set(STRATEGIES):
        raise ValueError("allocation must name exactly the three strategies")
    if sum(cfg["allocation"].values()) > 1.0 + 1e-9:
        raise ValueError("allocations exceed 100% of capital")
    return cfg


def with_overrides(cfg: dict, section: str, **kw) -> dict:
    return _merge(cfg, {section: kw})


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def var_dir(cfg: dict, *parts: str) -> Path:
    p = ROOT / cfg["paths"]["var"]
    for x in parts:
        p = p / x
    p.mkdir(parents=True, exist_ok=True)
    return p
