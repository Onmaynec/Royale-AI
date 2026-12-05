@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000067032\manifest.json" (
 echo Run recovery_prepare.bat first.
 pause
 exit /b 1
)
echo [1/3] Model 100k (greedy) versus RANDOM legal bot: 4 battles.
.venv\Scripts\python.exe -u main.py arena --a archive_models/universal_v020/000000067032 --b random --pairs 2 --seed 46001 --output reports/diagnose_greedy_random.json
if errorlevel 1 goto :error
echo [2/3] Same model (stochastic) versus RANDOM legal bot: 4 battles.
.venv\Scripts\python.exe -u main.py arena --a archive_models/universal_v020/000000067032 --b random --stochastic --pairs 2 --seed 46001 --output reports/diagnose_stochastic_random.json
if errorlevel 1 goto :error
echo [3/3] Same model (greedy) versus NOOP bot: 4 battles.
.venv\Scripts\python.exe -u main.py arena --a archive_models/universal_v020/000000067032 --b noop --pairs 2 --seed 46001 --output reports/diagnose_greedy_noop.json
if errorlevel 1 goto :error
echo Diagnostics complete. Send three reports/diagnose_*.json files.
pause
exit /b 0
:error
echo A diagnostic battle failed; send the console error and *.progress.jsonl.
pause
exit /b 1
