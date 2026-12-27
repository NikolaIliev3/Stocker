@echo off
rem Prepares Stocker the first time, then starts it.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
if exist "env\Scripts\python.exe" set "PY=env\Scripts\python.exe"
if not defined PY py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Stocker needs Python 3.11 or newer. Get it from https://www.python.org/downloads/ and open this file again.
  if not defined STOCKER_QUIET pause
  exit /b 1
)
%PY% first_start.py
if errorlevel 1 (
  if not defined STOCKER_QUIET pause
  exit /b 1
)
if "%~1"=="--prepare-only" exit /b 0
start "" "env\Scripts\pythonw.exe" "Stocker.pyw"
