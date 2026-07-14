@echo off
setlocal
cd /d "%~dp0"

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [Setup] Creating the project virtual environment...
    python -m venv "%~dp0.venv"
    if errorlevel 1 goto :error

    echo [Setup] Installing dependencies. This may take several minutes...
    "%VENV_PYTHON%" -m pip install -r "%~dp0install\requirements.txt"
    if errorlevel 1 goto :error
)

echo [Run] Starting ELMA-7F visual servo simulation...
echo [Run] Focus the High ^& Low Camera Servo window and press Q to stop.
"%VENV_PYTHON%" "%~dp0visual_servo.py"
if errorlevel 1 goto :error

exit /b 0

:error
echo.
echo [Error] The simulation did not start successfully.
echo Copy the error message above when asking for help.
pause
exit /b 1
