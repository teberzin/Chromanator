@echo off
cd /d %~dp0
call venv\Scripts\activate

echo ==================================================
echo Launching Chromanator Desktop GUI (PyQt6)...
echo ==================================================

python chromanator_gui.py

if %errorlevel% neq 0 (
    echo.
    echo ERROR: The application crashed or failed to start.
    echo Please check the error message above.
    pause
)
