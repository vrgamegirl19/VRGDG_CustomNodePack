@echo off
setlocal
if "%~1"=="" (
  echo Drag one or more videos onto this file.
  pause
  exit /b 1
)
set "PY=%~dp0..\..\..\..\..\..\python_embeded\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0scripts\vibe90s.py" %*
pause
