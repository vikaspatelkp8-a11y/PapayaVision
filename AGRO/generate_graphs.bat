@echo off
title AgroVision - Generate Model Metric & Comparison Graphs
echo ======================================================================
echo    Generating AgroVision Model Metrics & Comparison PNG Graphs...
echo ======================================================================
cd /d "%~dp0\backend"
py -3.11 generate_metric_graphs.py
if %ERRORLEVEL% NEQ 0 (
    python generate_metric_graphs.py
)
echo.
echo Opening output directory...
start "" "%~dp0backend\metric_graphs"
echo Done!
pause
