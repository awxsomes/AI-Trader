"""Forwarder only. The Windows tasks Momentum_Acct2 and Benchmark_Acct3 call
this path; the code now lives in archive/. Delete this folder after those tasks
have been disabled. Nothing in the new platform imports this file."""
import runpy
from pathlib import Path

TARGET = (Path(__file__).resolve().parents[1] / "archive" /
          "2026-12-12_legacy_ai_trader" / "live" / "momentum_trade.py")
runpy.run_path(str(TARGET), run_name="__main__")
