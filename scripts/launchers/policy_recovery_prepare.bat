@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
echo PREPARE: back up ALL available complete checkpoints, then validate resume to 150k.
.venv\Scripts\python.exe -u main.py preserve --run runs/universal_v020 --dest archive_models/universal_v020
if errorlevel 1 goto fail
if not exist "archive_models\universal_v020\000000083448\manifest.json" (echo Missing frozen 125k checkpoint. & goto fail)
.venv\Scripts\python.exe -u main.py train --config configs/train_policy_recovery.json --resume --steps 150000 --dry-run
if errorlevel 1 goto fail
echo No learning performed. Archived checkpoints and preflight verified.
pause
exit /b 0
:fail
echo Preflight failed. Do NOT start another training run.
pause
exit /b 1
