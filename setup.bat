@echo off
rem One-time setup: creates .venv and installs the calibrator (with test mode).
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.10+ is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  python -m venv .venv || (pause & exit /b 1)
)
echo Installing packages (needs internet, one time only)...
.venv\Scripts\python -m pip install --upgrade pip >nul
.venv\Scripts\python -m pip install -e ".[testmode]" || (echo. & echo Install failed. See the messages above. & pause & exit /b 1)
echo.
echo Done. Double-click "Start Calibrator.bat" to run it.
pause
