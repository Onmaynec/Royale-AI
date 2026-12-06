@echo off
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
title Royale AI - Control Center
:menu
cls
echo ========================================================
echo              ROYALE AI - CONTROL CENTER
 echo ========================================================
echo  1. Training dashboard
echo  2. Policy health (existing reports)
echo  3. Compare 100k vs 51k (stochastic)
echo  4. Compare 125k vs 100k (stochastic)
echo  5. Prepare 150k experiment (BACKUP + DRY RUN)
echo  6. Run 150k experiment (TRAINING - CHANGES WEIGHTS)
echo  7. Evaluate 150k vs 125k (stochastic)
echo  8. Diagnose policy actions (16 battles)
echo  9. Diagnose model loading
echo 10. Organize project root safely
echo 11. Undo last project cleanup
echo  0. Exit
 echo ========================================================
set "option="
set /p "option=Choose number: "
if "%option%"=="1" (call :launch "refresh_dashboard.bat" & goto menu)
if "%option%"=="2" (call :launch "policy_health.bat" & goto menu)
if "%option%"=="3" (call :launch "baseline_stochastic_evaluate.bat" & goto menu)
if "%option%"=="4" (call :launch "recovery_stochastic_evaluate.bat" & goto menu)
if "%option%"=="5" (call :launch "policy_recovery_prepare.bat" & goto menu)
if "%option%"=="6" goto train
if "%option%"=="7" (call :launch "policy_recovery_evaluate.bat" & goto menu)
if "%option%"=="8" (call :launch "arena_action_diagnose.bat" & goto menu)
if "%option%"=="9" (call :launch "arena_load_doctor.bat" & goto menu)
if "%option%"=="10" (goto cleanup)
if "%option%"=="11" (goto restore)
if "%option%"=="0" (exit /b 0)
echo Invalid option.
pause
goto menu
:launch
if exist "%~dp0%~1" (
  call "%~dp0%~1"
) else if exist "%~dp0scripts\launchers\%~1" (
  call "%~dp0scripts\launchers\%~1"
) else (
  echo Launcher not found: %~1
  pause
)
goto :eof
:python
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0scripts\organize_project.py" %*
) else (
  py -3 "%~dp0scripts\organize_project.py" %*
)
goto :eof
:cleanup
call :python --preview
if errorlevel 1 (pause & goto menu)
echo.
echo This will move known launchers and old documents, but NEVER training weights.
set "agree="
set /p "agree=Type CLEAN to apply changes (anything else cancels): "
if /I not "%agree%"=="CLEAN" goto menu
call :python --apply
pause
goto menu
:restore
echo Restoring last cleanup requires original file names to be free.
set "agree="
set /p "agree=Type RESTORE to undo (anything else cancels): "
if /I not "%agree%"=="RESTORE" goto menu
call :python --restore-latest
pause
goto menu
:train
echo Training to 150000 steps modifies the current training run!
set "agree="
set /p "agree=Type TRAIN to proceed (anything else cancels): "
if /I not "%agree%"=="TRAIN" goto menu
call :launch "policy_recovery_train.bat"
goto menu
