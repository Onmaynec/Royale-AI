@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000067032\manifest.json" (
 echo Frozen 100k reference is missing. First run recovery_prepare.bat.
 pause
 exit /b 1
)
echo EXPERIMENT: one change only - PPO epochs 2 to 4, total goal 125000 steps.
echo Existing 100k model stays archived outside the run.
.venv\Scripts\python.exe main.py train --config configs/train_recovery.json --resume --steps 125000
if errorlevel 1 echo Training failed or stopped. Original archive is intact.
pause
