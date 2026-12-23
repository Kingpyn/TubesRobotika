@echo off
REM One-click setup and full run for Windows.
REM Usage: double-click this file, or run "RUN_ME.bat --fast" in Command Prompt.
cd /d "%~dp0"

if not exist venv (
    echo === Creating virtual environment ===
    python -m venv venv
    if errorlevel 1 goto :err
)
call venv\Scripts\activate.bat

echo === Installing packages (first time takes a few minutes) ===
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto :err

echo === Smoke test ===
python scripts\smoke_test.py
if errorlevel 1 goto :err

echo === Full study ===
python run_all.py %*
if errorlevel 1 goto :err

echo.
echo DONE. Results are in the results folder.
pause
exit /b 0

:err
echo.
echo Something failed. See the troubleshooting table in README.md.
pause
exit /b 1
