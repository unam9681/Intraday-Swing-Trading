@echo off
rem Runs the Nifty 50 setup scan, logs output, and opens today's report.
cd /d "%~dp0"
if not exist reports mkdir reports
".venv\Scripts\python.exe" -I nifty_scanner.py > reports\last_run.log 2>&1
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set TODAY=%%d
if exist "reports\scan_%TODAY%.html" start "" "reports\scan_%TODAY%.html"
