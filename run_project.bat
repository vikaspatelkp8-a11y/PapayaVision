@echo off
title PapayaVision AI - Project Launcher

echo ======================================================================
echo                Starting PapayaVision AI System
echo       Intelligent Papaya Ripeness and Defect Detection
echo ======================================================================

set SCRIPT_DIR=%~dp0

if exist "%SCRIPT_DIR%backend" (
    set BASE_DIR=%SCRIPT_DIR%
) else (
    set BASE_DIR=%SCRIPT_DIR%AGRO\
)

echo [1/2] Launching Backend Server (FastAPI on http://127.0.0.1:8000)...
start "PapayaVision AI - Backend" cmd /k "cd /d %BASE_DIR%backend && venv2\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload"

ping 127.0.0.1 -n 4 >nul

echo [2/2] Launching Frontend Server (Vite on http://127.0.0.1:5173)...
start "PapayaVision AI - Frontend" cmd /k "cd /d %BASE_DIR%frontend && npm.cmd run dev"

ping 127.0.0.1 -n 3 >nul

echo Opening browser at http://localhost:5173...
start http://localhost:5173

echo ======================================================================
echo Both Backend and Frontend services are running in background windows.
echo - Frontend UI: http://127.0.0.1:5173
echo - Backend API: http://127.0.0.1:8000/docs
echo ======================================================================
echo.
echo Leave the two opened command prompt windows running while using the app.
echo Press any key to close this launcher window.
pause
