@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=src
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -m ramcheck.ui.app
) else (
  start "" pythonw -m ramcheck.ui.app
)
