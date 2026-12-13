@echo off
REM Forwarder only. The Windows task "PatternTrader" calls this path; the code
REM now lives in archive\2026-12-12_legacy_ai_trader\patterns. Delete this
REM folder after that task has been disabled.
call "%~dp0..\archive\2026-12-12_legacy_ai_trader\patterns\run_patterns.bat" %*
