@echo off
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Run setup.bat first.
  pause
  exit /b 1
)
if exist "runs\universal_v020\checkpoints\index.json" (
  echo Previous training exists. To preserve progress, use resume_training.bat.
  pause
  exit /b 1
)
.venv\Scripts\python.exe main.py train --config configs/train.json
if errorlevel 1 echo Training exited with an error. See details above.
pause
