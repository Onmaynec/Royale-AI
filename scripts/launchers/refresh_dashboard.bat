@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
echo Updating training reports for the latest checkpoint and metrics...
.venv\Scripts\python.exe main.py intelligence --run runs/universal_v020 --output reports/intelligence.json
if errorlevel 1 goto fail
.venv\Scripts\python.exe main.py report --run runs/universal_v020 --output reports/training_dashboard.html --verify-hashes
if errorlevel 1 goto fail
echo.
echo Latest reports: reports\intelligence.json and reports\training_dashboard.html
start "" "reports\training_dashboard.html"
pause
exit /b 0
:fail
echo Report generation failed. Read the error above. Training files are unchanged.
pause
exit /b 1
