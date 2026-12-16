"""Forwarder only. The Windows tasks Momentum_Acct2 and Benchmark_Acct3 call
this path; the code now lives in archive/. Delete this folder after those tasks
have been disabled. Nothing in the new platform imports this file."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qtp.execution.awake import keep_awake  # noqa: E402

TARGET = (Path(__file__).resolve().parents[1] / "archive" /
          "2026-12-12_legacy_ai_trader" / "live" / "momentum_trade.py")
with keep_awake():
    runpy.run_path(str(TARGET), run_name="__main__")
