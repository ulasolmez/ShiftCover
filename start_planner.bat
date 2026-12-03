@echo off
REM Simplex Planner - first run creates a private Python environment, then starts the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment (first run only)...
  py -3 -m venv .venv || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements-planner.txt
)
".venv\Scripts\python.exe" run_planner.py
pause
