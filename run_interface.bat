@echo off
rem Change directory to the location of this script
cd /d "%~dp0"

echo Starting Voice Detection Interface...
echo Using Python at: %~dp0.venv\Scripts\python.exe

".\.venv\Scripts\python.exe" app.py

if %errorlevel% neq 0 (
    echo.
    echo An error occurred!
    pause
)
