@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "REQUIREMENTS=%~dp0install\requirements.txt"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

if not exist "%VENV_PYTHON%" goto :create_venv

rem A virtual environment copied from another PC is not portable.
"%VENV_PYTHON%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :rebuild_venv
goto :ensure_dependencies

:rebuild_venv
set "BROKEN_VENV=.venv_invalid_%RANDOM%"
echo [Setup] The existing .venv is not usable on this computer.
echo [Setup] Moving it to %BROKEN_VENV% and creating a new environment...
move "%VENV_DIR%" "%~dp0%BROKEN_VENV%" >nul
if errorlevel 1 goto :error

:create_venv
echo [Setup] Creating a Python 3.10-3.12 virtual environment...
where py >nul 2>&1
if errorlevel 1 goto :create_with_python

py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto :create_with_py312
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 goto :create_with_py311
py -3.10 -c "import sys" >nul 2>&1
if not errorlevel 1 goto :create_with_py310

echo [Error] Python Launcher was found, but Python 3.10, 3.11, or 3.12 is not installed.
echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
goto :error

:create_with_py312
py -3.12 -m venv "%VENV_DIR%"
goto :venv_created

:create_with_py311
py -3.11 -m venv "%VENV_DIR%"
goto :venv_created

:create_with_py310
py -3.10 -m venv "%VENV_DIR%"
goto :venv_created

:create_with_python
where python >nul 2>&1
if errorlevel 1 (
    echo [Error] Python was not found.
    echo Install 64-bit Python 3.12 and enable "Add python.exe to PATH".
    echo Download: https://www.python.org/downloads/windows/
    goto :error
)
python -c "import sys; raise SystemExit(0 if (3, 10) ^<= sys.version_info[:2] ^<= (3, 12) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [Error] The available Python version is not supported.
    echo Install 64-bit Python 3.10, 3.11, or 3.12.
    goto :error
)
python -m venv "%VENV_DIR%"

:venv_created
if errorlevel 1 goto :error
if not exist "%VENV_PYTHON%" goto :error

:ensure_dependencies
rem Check actual imports instead of assuming that an existing .venv is complete.
"%VENV_PYTHON%" -c "import mujoco, cv2, glfw, numpy, matplotlib" >nul 2>&1
if not errorlevel 1 goto :dependencies_ready

echo [Setup] One or more required packages are missing.
echo [Setup] Installing MuJoCo and the minimal simulation dependencies...
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto :error
"%VENV_PYTHON%" -m pip install -r "%REQUIREMENTS%"
if errorlevel 1 goto :error

:dependencies_ready
"%VENV_PYTHON%" -c "import sys, mujoco, cv2, glfw, numpy, matplotlib; print('[Ready] Python ' + sys.version.split()[0] + ', MuJoCo ' + mujoco.__version__ + ', OpenCV ' + cv2.__version__)"
if errorlevel 1 goto :error

if /I "%~1"=="--check" (
    echo [Check] The Windows runtime environment is ready.
    exit /b 0
)

echo [Run] Starting ELMA-7F visual servo simulation...
echo [Run] Click the same target feature in both camera views, then press SPACE.
echo [Run] SPACE: start/pause, R: reselect targets, Q: quit.
"%VENV_PYTHON%" "%~dp0visual_servo.py"
if errorlevel 1 goto :error

exit /b 0

:error
echo.
echo [Error] Setup or simulation startup failed.
echo Copy the complete error message above when asking for help.
pause
exit /b 1
