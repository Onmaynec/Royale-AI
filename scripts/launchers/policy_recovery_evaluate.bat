@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000083448\manifest.json" (echo Original 125k checkpoint not archived! & pause & exit /b 1)
echo Comparing NEW stochastic model with frozen 125k model (40 battles).
.venv\Scripts\python.exe -u main.py arena --a runs/universal_v020 --b archive_models/universal_v020/000000083448 --stochastic --pairs 20 --seed 49001 --output reports/150k_vs_125k_stochastic.json
if errorlevel 1 echo Evaluation failed. No training data was changed.
pause
