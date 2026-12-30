@echo off
setlocal
title Lumina3D — 3D Relight & DSLR Bokeh Studio
cd /d "%~dp0"

echo ========================================================
echo   Lumina3D — 3D Relight ^& DSLR Bokeh Photo Studio
echo   Starting local backend on http://127.0.0.1:8082
echo ========================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

start "" "http://127.0.0.1:8082"
python server.py --port 8082
pause
