@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
if not exist "archive_models\universal_v020\000000083448\manifest.json" (
 echo First run policy_recovery_prepare.bat to preserve the original 125k checkpoint.
 pause
 exit /b 1
)
echo EXPERIMENT: continue to 150000 TOTAL steps, change ONE setting: ppo_ent_coef 0.01 to 0.001.
echo This is an unproven PPO ablation; it may improve or worsen the policy.
.venv\Scripts\python.exe -u main.py train --config configs/train_policy_recovery.json --resume --steps 150000
if errorlevel 1 echo Training failed. Original 125k checkpoint remains archived.
pause
