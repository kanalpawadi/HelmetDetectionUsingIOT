@echo off
title Helmet Detection
cd /d "%~dp0"

echo ==================================================
echo   Helmet Detection - ESP32-CAM + YOLOv8
echo ==================================================
echo.

rem --- First run only: create the virtual environment and install libraries
if not exist ".venv\Scripts\python.exe" (
    echo [setup] First run: creating virtual environment...
    python -m venv .venv || goto :nopython
    echo [setup] Installing libraries, this takes a few minutes...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r detection\requirements.txt || goto :failed
)

if not exist "detection\models\best.pt" (
    echo [error] Model not found: detection\models\best.pt
    goto :end
)

echo Make sure the laptop Mobile Hotspot is ON and the ESP32-CAM is powered.
echo The dashboard opens in your browser when the camera is found.
echo Press Q in the video window or Ctrl+C here to stop.
echo.

".venv\Scripts\python.exe" detection\detect.py --open-browser %*
goto :end

:nopython
echo [error] Python was not found. Install Python 3.10+ from python.org
echo         and tick "Add python.exe to PATH".
goto :end

:failed
echo [error] Installing the libraries failed. Check the internet connection.

:end
echo.
pause
