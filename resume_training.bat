@echo off
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv; run setup.bat first.
  pause
  exit /b 1
)
if not exist "runs\universal_v020\checkpoints\index.json" (
  echo No checkpoint found in runs\universal_v020.
  echo Copy the ENTIRE previous runs\universal_v020 folder here before resuming.
  pause
  exit /b 1
)
set TARGET=%~1
if "%TARGET%"=="" set TARGET=100000
echo CONTINUE training toward %TARGET% total timesteps (not extra timesteps).
.venv\Scripts\python.exe main.py train --config configs/train.json --resume --steps %TARGET%
if errorlevel 1 echo Resume stopped/refused; previous checkpoint was not deleted.
pause
