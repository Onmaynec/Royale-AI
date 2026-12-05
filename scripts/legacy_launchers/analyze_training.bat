@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv; run setup.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe main.py status --run runs/universal_v020 --verify-hashes
if errorlevel 1 goto failed
.venv\Scripts\python.exe main.py report --run runs/universal_v020 --output reports/training_dashboard.html
if errorlevel 1 goto failed
start "" "reports\training_dashboard.html"
goto end
:failed
echo Analysis failed; see message above.
:end
pause
