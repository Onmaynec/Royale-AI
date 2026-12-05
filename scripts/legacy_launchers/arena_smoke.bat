@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000067032\manifest.json" (
 echo Run recovery_prepare.bat first.
 pause
 exit /b 1
)
echo QUICK test: 1 seed, 2 battles, both sides. Does not train or change weights.
.venv\Scripts\python.exe -u main.py arena --a archive_models/universal_v020/000000067032 --b archive_models/universal_v020/000000034200 --pairs 1 --seed 42001 --output reports/smoke_100k_vs_51k.json
if errorlevel 1 echo Smoke test failed. Check the traceback and reports/smoke_100k_vs_51k.progress.jsonl.
pause
