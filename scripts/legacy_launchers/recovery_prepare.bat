@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe main.py intelligence --run runs/universal_v020 --output reports/intelligence.json
if errorlevel 1 goto fail
.venv\Scripts\python.exe main.py preserve --run runs/universal_v020 --dest archive_models/universal_v020
if errorlevel 1 goto fail
.venv\Scripts\python.exe main.py train --config configs/train_recovery.json --resume --steps 125000 --dry-run
if errorlevel 1 goto fail
echo.
echo Preparation complete. Original run and full checkpoints are preserved.
goto end
:fail
echo Preparation failed. Do not start recovery experiment.
:end
pause
