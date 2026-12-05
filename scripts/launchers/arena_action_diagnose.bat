@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000067032\manifest.json" (
 echo Run recovery_prepare.bat first.
 pause
 exit /b 1
)
set "MODEL=archive_models/universal_v020/000000067032"
set "SEED=47101"
echo [1/4] Greedy vs noop: card placement trace (4 battles)
.venv\Scripts\python.exe -u main.py arena --a %MODEL% --b noop --pairs 2 --seed %SEED% --output reports/trace_greedy_noop.json
if errorlevel 1 goto :error
echo [2/4] Stochastic vs noop: card placement trace (4 battles)
.venv\Scripts\python.exe -u main.py arena --a %MODEL% --b noop --stochastic --pairs 2 --seed %SEED% --output reports/trace_stochastic_noop.json
if errorlevel 1 goto :error
echo [3/4] Greedy vs random: card placement trace (4 battles)
.venv\Scripts\python.exe -u main.py arena --a %MODEL% --b random --pairs 2 --seed %SEED% --output reports/trace_greedy_random.json
if errorlevel 1 goto :error
echo [4/4] Stochastic vs random: card placement trace (4 battles)
.venv\Scripts\python.exe -u main.py arena --a %MODEL% --b random --stochastic --pairs 2 --seed %SEED% --output reports/trace_stochastic_random.json
if errorlevel 1 goto :error
echo Action trace finished. Send reports/trace_*.json
pause
exit /b 0
:error
echo ERROR. Send the .progress.jsonl and console output.
pause
exit /b 1
