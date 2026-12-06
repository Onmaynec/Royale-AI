@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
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
for /f "delims=" %%v in ('".venv\Scripts\python.exe" main.py --version') do set "RA_VERSION=%%v"
echo             ROYALE AI v%RA_VERSION% - ANDROID USB
echo ========================================================
echo 1. Check USB and foreground game
echo 2. Optional: save automatic geometry profile
echo 3. Add named card templates (optional, manual profile)
echo 4. Capture screenshot
echo 5. LIVE observe vision (NO PROFILE, NO TOUCHES)
echo 6. LIVE manual test (PRIVATE TRAINING ONLY; A/ENTER arm; SPACE/Q stop)
echo 7. Legacy manual calibration (optional)
echo 8. OFFLINE replay saved reports (NO USB, NO TOUCHES)
echo 9. Show loaded version and file paths
echo 0. Exit
choice /c 1234567890 /n /m "Choose: "
if errorlevel 10 exit /b 0
if errorlevel 9 goto version
if errorlevel 8 goto replay
if errorlevel 7 goto manual
if errorlevel 6 goto execute
if errorlevel 5 goto observe
if errorlevel 4 goto capture
if errorlevel 3 goto sample
if errorlevel 2 goto calibrate
if errorlevel 1 goto doctor
goto menu
:version
".venv\Scripts\python.exe" -u main.py phone version
goto done
:replay
".venv\Scripts\python.exe" -u main.py phone replay
goto done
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
echo Manual confirmation required after two stable HUD frames.
echo Private training battle only. Do not play manually. SPACE/ESC/Q stops the test.
".venv\Scripts\python.exe" -u main.py phone run --execute
:done
pause
goto menu
