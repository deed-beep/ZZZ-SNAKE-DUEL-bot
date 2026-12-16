@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYEXE=%SNAKE_PYTHON%"
if not defined PYEXE if exist ".venv\Scripts\python.exe" set "PYEXE=%CD%\.venv\Scripts\python.exe"
if not defined PYEXE if exist "C:\Hearth\models\.venv\Scripts\python.exe" set "PYEXE=C:\Hearth\models\.venv\Scripts\python.exe"
if not defined PYEXE set "PYEXE=python"
if not exist "%~dp0run.py" (
  echo Missing launcher "%~dp0run.py". Extract the whole zip before running.
  exit /b 2
)
"%PYEXE%" -B -u -X utf8 "%~dp0run.py" %*
exit /b %errorlevel%
