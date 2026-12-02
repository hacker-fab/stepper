@echo off
rem Drag two or more run folders (src\map_runs\run_...) onto this file to compare them side by side.
rem Prints the table and saves it as compare_runs.csv in this folder.
setlocal
cd /d "%~dp0"
set "TOBY=C:\Users\User\Desktop\stepper-pyside"
set "PY=python"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else if exist "%TOBY%\venv\Scripts\python.exe" (
    set "PY=%TOBY%\venv\Scripts\python.exe"
)
if "%~1"=="" (
    echo Drag two run folders from src\map_runs onto this file.
    pause
    exit /b
)
"%PY%" tools\compare_runs.py %* --csv compare_runs.csv
pause
