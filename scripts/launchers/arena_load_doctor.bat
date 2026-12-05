@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Missing virtualenv. Run setup.bat first. & pause & exit /b 1)
echo Checking where RoyaleLearn model loading stops; no training or battles.
.venv\Scripts\python.exe -u -m royale_ai.training.load_probe --seconds 90 --stack-after 15
if errorlevel 1 (
 echo Model load did not complete. Send reports\model_load_diagnostic.json, reports\model_load_console.txt and reports\model_load_stack.txt
) else (
 echo Model loading OK. Run arena_action_diagnose.bat again and send its output if still stuck.
)
pause
