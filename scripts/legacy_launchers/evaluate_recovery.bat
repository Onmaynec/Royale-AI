@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
echo Evaluating the latest model against the frozen 100k model, both seats, same seeds.
.venv\Scripts\python.exe -u main.py arena --a runs/universal_v020 --b archive_models/universal_v020/000000067032 --pairs 20 --seed 42001 --output reports/recovery_vs_100k.json
if errorlevel 1 echo Evaluation failed. Read the traceback; no training files were changed.
pause
