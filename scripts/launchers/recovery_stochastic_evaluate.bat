@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000067032\manifest.json" (echo Run recovery_prepare.bat first. & pause & exit /b 1)
echo Comparing latest and 100k STOCHASTIC policies (40 battles).
.venv\Scripts\python.exe -u main.py arena --a runs/universal_v020 --b archive_models/universal_v020/000000067032 --stochastic --pairs 20 --seed 48001 --output reports/recovery_vs_100k_stochastic.json
if errorlevel 1 echo Evaluation failed; previous checkpoints are intact.
pause
