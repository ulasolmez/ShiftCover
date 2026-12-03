@echo off
REM Build a stand-alone SimplexPlanner.exe (folder build) with PyInstaller.
REM Output: dist\SimplexPlanner\SimplexPlanner.exe  (zip the whole folder to share)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements-planner.txt
)
".venv\Scripts\python.exe" -m pip install pyinstaller
".venv\Scripts\pyinstaller.exe" --noconfirm --clean --onedir --name SimplexPlanner ^
  --add-data "planner\static;planner\static" ^
  --hidden-import solver --hidden-import groundstar_import --hidden-import access_parser ^
  --collect-all ortools --collect-submodules planner ^
  --exclude-module pkg_resources --exclude-module matplotlib --exclude-module tkinter ^
  --exclude-module streamlit --exclude-module IPython --exclude-module scipy ^
  run_planner.py
echo.
echo Done: dist\SimplexPlanner\SimplexPlanner.exe
pause
