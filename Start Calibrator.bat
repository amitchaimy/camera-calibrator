@echo off
rem Starts the calibrator UI and opens it in your browser. Close this window to quit.
cd /d "%~dp0"
if not exist .venv\Scripts\pv-autocal.exe (
  echo First run: setting up...
  call setup.bat || exit /b 1
)
.venv\Scripts\pv-autocal.exe ui
if errorlevel 1 pause
