@echo off
rem Updates the PAPER swing portfolio (no real orders) after the close and opens its dashboard.
cd /d "%~dp0"
if not exist reports mkdir reports
".venv\Scripts\python.exe" swing_paper.py --open >> reports\swing_run.log 2>&1
