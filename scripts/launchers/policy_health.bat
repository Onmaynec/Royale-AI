@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe -u main.py policy-health --reports reports --output reports/policy_health.json
if errorlevel 1 (echo Policy traces missing or invalid. Run arena_action_diagnose.bat. & pause & exit /b 1)
echo Policy diagnostic saved in reports\policy_health.json
pause
