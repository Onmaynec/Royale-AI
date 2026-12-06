@echo off
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
title Royale AI - Research Lab
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" main.py lab menu
) else (
  py -3.12 main.py lab menu
)
if errorlevel 1 pause
