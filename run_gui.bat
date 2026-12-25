@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0" || goto error
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv || goto error
)
set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" -c "import chimera" 2>nul || (
    "%PYTHON%" -m pip install -e . || goto error
)
"%PYTHON%" chimera_gui.py || goto error
exit /b 0

:error
pause
exit /b 1
