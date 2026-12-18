@echo off
rem Runs today's PAPER trading session (no real orders) and opens the dashboard.
cd /d "%~dp0"
if not exist reports mkdir reports
".venv\Scripts\python.exe" paper_trader.py >> reports\paper_run.log 2>&1
