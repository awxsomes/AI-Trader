"""Data checks. A failed check blocks trading rather than degrading silently."""
from __future__ import annotations

import numpy as np
import pandas as pd

from qtp.data.panel import Panel


class DataQualityError(RuntimeError):
    pass


def check_long_bars(df: pd.DataFrame) -> dict:
    """Validate and clean long bars (symbol, t, open, high, low, close, volume)."""
    n0 = len(df)
    dup = int(df.duplicated(["symbol", "t"]).sum())
    df = df.drop_duplicates(["symbol", "t"], keep="last")
    px = df[["open", "high", "low", "close"]]
    bad = (px <= 0).any(axis=1) | px.isna().any(axis=1) | \
          (df["high"] < df[["open", "close"]].max(axis=1) * (1 - 1e-6)) | \
          (df["low"] > df[["open", "close"]].min(axis=1) * (1 + 1e-6)) | (df["volume"] < 0)
    return {"rows_in": n0, "duplicates": dup, "invalid": int(bad.sum()),
            "clean": df[~bad].sort_values(["symbol", "t"], ignore_index=True)}


def coverage(panel: Panel) -> pd.Series:
    return pd.Series(np.isfinite(panel.fields["close"]).mean(axis=0), index=panel.symbols)


def require_fresh(last_end: pd.Timestamp, expected_end: pd.Timestamp, what: str):
    if last_end < expected_end:
        raise DataQualityError(f"stale {what}: newest bar ends {last_end}, expected {expected_end}")
