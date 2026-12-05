@echo off
setlocal
cd /d "%~dp0"
title Royale AI - Android USB Vision
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Use the existing training environment or install capture dependencies in a separate venv.
  pause
  exit /b 1
)
:menu
cls
echo ========================================================
echo             ROYALE AI v0.5.4 - ANDROID USB
echo ========================================================
echo 1. Check USB and foreground game
echo 2. Optional: save automatic geometry profile
echo 3. Add named card templates (optional, manual profile)
echo 4. Capture screenshot
echo 5. LIVE observe vision (NO PROFILE, NO TOUCHES)
echo 6. LIVE test with touches (A to arm; Q to stop)
echo 7. Legacy manual calibration (optional)
echo 0. Exit
choice /c 12345670 /n /m "Choose: "
if errorlevel 8 exit /b 0
if errorlevel 7 goto manual
if errorlevel 6 goto execute
if errorlevel 5 goto observe
if errorlevel 4 goto capture
if errorlevel 3 goto sample
if errorlevel 2 goto calibrate
if errorlevel 1 goto doctor
goto menu
:doctor
".venv\Scripts\python.exe" -u main.py phone doctor
goto done
:calibrate
".venv\Scripts\python.exe" -u main.py phone calibrate
goto done
:manual
".venv\Scripts\python.exe" -u main.py phone calibrate --manual
goto done
:sample
".venv\Scripts\python.exe" -u main.py phone sample
goto done
:capture
".venv\Scripts\python.exe" -u main.py phone capture
goto done
:observe
".venv\Scripts\python.exe" -u main.py phone run
goto done
:execute
echo Use a private training battle only. This is the visual baseline, not the PPO model.
".venv\Scripts\python.exe" -u main.py phone run --execute
:done
pause
goto menu
